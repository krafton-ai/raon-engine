"""DFlash2's two-tap grouped convolution with the original BF16 roundings."""
from functools import lru_cache, wraps

import mlx.core as mx
from mlx import nn


_SOURCE = r"""
const uint index = thread_position_in_grid.x;
if (index >= Rows * Width) return;
const uint row = index / Width;
const uint col = index % Width;
const uint group = col / GroupSize;
const uint coeff = row * 2 * (Width / GroupSize) + group;
const float c0 = float(bfloat16_t(float(base[col]) + float(delta[coeff])));
const float c1 = float(bfloat16_t(float(base[Width + col]) + float(delta[coeff + Width / GroupSize])));
const float previous = row ? float(input[index - Width]) : 0.0f;
const float active = row % BlockSize ? 1.0f : 0.0f;
const float a0 = float(bfloat16_t(c0 * float(input[index])));
const float a1 = float(bfloat16_t(c1 * previous));
const float shifted = float(bfloat16_t(a1 * active));
result[index] = bfloat16_t(a0 + shifted);
"""


@lru_cache(maxsize=1)
def kernel():
    return mx.fast.metal_kernel(name="raon_dflash2_conv_two_tap", source=_SOURCE,
                                input_names=["input", "delta", "base"], output_names=["result"])


def _compile_draft_phases(draft, baseline):
    """Reuse the fixed-shape work between variable-length attention calls."""
    warmed = set()

    def prepare_attention(residual, index):
        layer = f"layers.{index}."
        normed = mx.fast.rms_norm(residual, draft.W(layer + "input_layernorm.weight"), draft.eps)
        return draft._conv_prepare(normed, layer + "attention_conv.")

    first = mx.compile(lambda embeds: prepare_attention(embeds, 0))

    def after_attention(index):
        layer = f"layers.{index}."
        mlp = layer + "mlp."
        conv = layer + "mlp_conv."

        @mx.compile
        def phase(attended, coefficients, residual):
            residual = draft._conv_finish(attended, coefficients, layer + "attention_conv.") + residual
            normed = mx.fast.rms_norm(residual, draft.W(layer + "post_attention_layernorm.weight"), draft.eps)
            x, coefficients = draft._conv_prepare(normed, conv)
            gate = nn.silu(draft.mm(x, mlp + "gate_proj.weight"))
            hidden = gate * draft.mm(x, mlp + "up_proj.weight")
            down = draft.mm(hidden, mlp + "down_proj.weight")
            residual = draft._conv_finish(down, coefficients, conv) + residual
            if index + 1 < draft.L:
                values, coefficients = prepare_attention(residual, index + 1)
                return values, coefficients, residual
            return mx.fast.rms_norm(residual, draft.W("norm.weight"), draft.eps)

        return phase

    phases = [after_attention(i) for i in range(draft.L)]

    def hidden(embeds, position):
        width = embeds.shape[0]
        if not 2 <= width <= 24 or width != draft.block or embeds.dtype != mx.bfloat16:
            return baseline(embeds, position)
        if width not in warmed:
            # Initialize the package's exact convolution kernels before tracing.
            warmed.add(width)
            return baseline(embeds, position)
        residual = embeds
        values, coefficients = first(embeds)
        for i, phase in enumerate(phases):
            attended = draft._attn(values, i, position)
            result = phase(attended, coefficients, residual)
            if i + 1 == len(phases):
                return result
            values, coefficients, residual = result

    return hidden


def use_fused_draft_convolution(draft, package, *, compile_phases=False):
    if (not all(name in package for name in ("_grouped_conv", "_verify_kernel_try", "_exact_enabled"))
            or not package["_exact_enabled"]()):
        return
    hidden = draft._hidden
    if compile_phases:
        hidden = _compile_draft_phases(draft, hidden)
    validate = package["_verify_kernel_try"]

    @wraps(hidden)
    def hidden_with_convolution(*args, **kwargs):
        original = package["_grouped_conv"]

        def grouped(h, delta, base, block, groups, group_size, taps):
            def baseline():
                return original(h, delta, base, block, groups, group_size, taps)

            if taps != 2 or h.ndim != 2 or h.size == 0:
                return baseline()
            rows, width = h.shape
            if (width != groups * group_size or h.dtype != mx.bfloat16 or delta.dtype != h.dtype
                    or base.dtype != h.dtype or delta.shape != (rows, 2, groups)
                    or base.shape not in ((2, groups, group_size), (2, width))):
                return baseline()

            def fused():
                result, = kernel()(
                    inputs=[h, delta, base],
                    template=[("Rows", rows), ("Width", width), ("GroupSize", group_size), ("BlockSize", block)],
                    grid=(rows * width, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[h.shape], output_dtypes=[h.dtype],
                )
                return result

            return validate("draft_convolution", (rows, width, group_size, block), fused, baseline)

        package["_grouped_conv"] = grouped
        try:
            return hidden(*args, **kwargs)
        finally:
            package["_grouped_conv"] = original

    draft._hidden = hidden_with_convolution
