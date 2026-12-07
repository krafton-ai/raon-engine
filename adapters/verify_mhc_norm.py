"""Keep mHC gating within one SIMD group before the existing row normalization."""
from hashlib import sha256
from types import CellType, FunctionType

import mlx.core as mx

from adapters.verify_expert_major_down import ROUTE_TILE_CHANNELS

# The replacement preserves the normalization epilogue of this package kernel verbatim.
_PASS2_SOURCE = "07358cf23084577c549afd16a319b421291a83c3973083ace142085fc51a15f9"
_GATING = r"""
    threadgroup float pre[4];
    threadgroup float local_sums[32];
    threadgroup float local_inv[1];
    const uint lane = tid % 32;
    const uint sg = tid / 32;
    if (sg == 0) {
        float t = 0.0f;
        if (lane <= (uint)K) {
            for (int b = 0; b < NBLK; ++b) t += partial[(row * NBLK + b) * (K + 1) + lane];
        }
        const float inv_t = metal::rsqrt(simd_shuffle(t, K) / (float)D + prm[0]);
        const float z = (float)(bfloat16_t)t * inv_t;
        const float c = prm[12] * z + prm[13 + metal::clamp((int)lane - 8, 0, 8)];
        if (lane < 4) pre[lane] = 1.0f / (1.0f + metal::exp(-(prm[2] * z + prm[3 + lane])));
        if (lane >= 4 && lane < 8) {
            const uint i = lane - 4;
            post_out[row * 4 + i] = prm[1] / (1.0f + metal::exp(-(prm[7] * z + prm[8 + i])));
        }
        const int i = (lane % 16) / 4, j = lane % 4;
        float e = 0.0f;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                e += prm[23 + i * 3 + a] * simd_shuffle(c, 8 + a * 3 + b) * prm[23 + j * 3 + b];
        const float bound = -e / prm[35 + lane % 16];
        const float rho = metal::max(0.0f, simd_max(bound));
        if (lane < 16) {
            const float g = prm[22];
            res_out[row * 16 + lane] = (1.0f - g) * (i == j ? 1.0f : 0.0f) +
                g * (prm[35 + lane] + e / (1.0f + rho));
        }
        local_sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""


def bind_simd_mhc_norm(package):
    original = package["fused_mhc_norm"]
    if mx.default_device() != mx.gpu:
        return original
    if not isinstance(original, FunctionType):
        return original

    # DFlash2 wraps mHC to capture the streams used by the draft. Keep that wrapper intact.
    norm = original
    wrapped = "fmn" in original.__code__.co_freevars
    if wrapped:
        index = original.__code__.co_freevars.index("fmn")
        norm = original.__closure__[index].cell_contents
    if not isinstance(norm, FunctionType) or "decode_kernel" not in norm.__code__.co_names:
        return original
    source = norm.__globals__.get("_FUSED_SRC2_NORM")
    if not isinstance(source, str) or sha256(source.encode()).hexdigest() != _PASS2_SOURCE:
        return original

    start = source.index("    threadgroup float tail")
    end = source.index("    float xs[4];")
    epilogue = source[end:].replace("tail[s]", "pre[s]")
    kernel = mx.fast.metal_kernel(
        name="raon_verify_mhc_simd_gating",
        source=source[:start] + _GATING + epilogue,
        input_names=["partial", "new_rows", "prm", "w", "eps"],
        output_names=["normed", "post_out", "res_out", "normed32"],
    )
    decode_kernel = norm.__globals__["decode_kernel"]

    def apply_norm(**kwargs):
        if kwargs["threadgroup"] == (640, 1, 1) and 2 <= kwargs["grid"][1] <= 8:
            return kernel(**kwargs)
        return decode_kernel("pass2_norm")(**kwargs)

    def select_kernel(name):
        return apply_norm if name == "pass2_norm" else decode_kernel(name)

    # Keep all package helpers and state shared while changing kernel lookup only for this verifier.
    local_globals = {**norm.__globals__, "decode_kernel": select_kernel}
    adapted = FunctionType(norm.__code__, local_globals, norm.__name__, norm.__defaults__, norm.__closure__)
    if not wrapped:
        return adapted
    closure = list(original.__closure__)
    closure[index] = CellType(adapted)
    return FunctionType(original.__code__, original.__globals__, original.__name__, original.__defaults__,
                        tuple(closure))


def bind_tiled_expert_mhc(package, norm, final):
    """Bind the mHC consumers that read the down projection's channel tiles."""
    pass1 = package.get("_FUSED_SRC1_MOE")
    final_source = package.get("_FINAL_SRC")
    if (not isinstance(pass1, str) or not isinstance(final_source, str)
            or sha256(pass1.encode()).hexdigest() != "82436b50ce7980311f041cb2a6004332d0e1c512e36188d81f3eec5ccf591467"
            or sha256(final_source.encode()).hexdigest() != "fb17c8d610a022a3b817fdd4bca0f3782cd662d978e1925022f5a62348159cec"
            or not isinstance(norm, FunctionType) or not isinstance(final, FunctionType)):
        return None

    # DFlash2 captures the input streams around the actual normalization function.
    tap_slot = None
    norm_impl = norm
    if "fmn" in norm.__code__.co_freevars:
        tap_slot = norm.__code__.co_freevars.index("fmn")
        norm_impl = norm.__closure__[tap_slot].cell_contents
    for impl in (norm_impl, final):
        if not isinstance(impl, FunctionType) or "decode_kernel" not in impl.__code__.co_names:
            return None

    def specialize(impl, name, source, inputs, outputs):
        tile = ROUTE_TILE_CHANNELS
        kernel = mx.fast.metal_kernel(
            name=f"raon_verify_{name}_route_tiles",
            source=source.replace(
                "mo[(row * TOPK + kk) * H + h]",
                f"mo[row * TOPK * H + (h / {tile}) * TOPK * {tile} + kk * {tile} + h % {tile}]",
            ),
            input_names=inputs,
            output_names=outputs,
        )
        original = impl.__globals__["decode_kernel"]

        def decode_kernel(key):
            return kernel if key == name else original(key)

        namespace = {**impl.__globals__, "decode_kernel": decode_kernel}
        return FunctionType(impl.__code__, namespace, impl.__name__, impl.__defaults__, impl.__closure__)

    norm_tiled = specialize(
        norm_impl, "pass1_moe", pass1, ["rows", "mo", "mw", "sh", "post_in", "res_in", "phi"],
        ["new_rows", "partial"],
    )
    if tap_slot is not None:
        closure = list(norm.__closure__)
        closure[tap_slot] = CellType(norm_tiled)
        norm_tiled = FunctionType(norm.__code__, norm.__globals__, norm.__name__, norm.__defaults__, tuple(closure))
    final_tiled = specialize(
        final, "final", final_source, ["rows", "mo", "mw", "sh", "post_in", "res_in", "w", "eps"],
        ["normed"],
    )

    def tiled(parts):
        mo = parts[0]
        return mo.ndim == 4 and mo.shape[-2:] == (6, ROUTE_TILE_CHANNELS)

    def apply_norm(rows, branch, *args, **kwargs):
        kernel = norm_tiled if isinstance(branch, tuple) and tiled(branch) else norm
        return kernel(rows, branch, *args, **kwargs)

    def apply_final(rows, parts, *args):
        kernel = final_tiled if tiled(parts) else final
        return kernel(rows, parts, *args)

    return apply_norm, apply_final
