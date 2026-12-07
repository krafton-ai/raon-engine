"""Combine draft Q/K normalization and rotation with temporary K/V assembly."""

from pathlib import Path
import math

import mlx.core as mx


def use_fused_draft_attention_epilogue(draft, package):
    if (draft.nh, draft.nkv, draft.hd) != (20, 5, 128):
        return
    stems = tuple(f"layers.{i}.self_attn." for i in range(draft.L))
    gains = tuple((draft.W(stem + "q_norm.weight"), draft.W(stem + "k_norm.weight")) for stem in stems)
    if any(gain.dtype != mx.bfloat16 or gain.shape != (128,) for pair in gains for gain in pair):
        return

    kernel = mx.fast.metal_kernel(
        name="raon_draft_qk_and_kv_append",
        source=Path(__file__).with_name("draft_attention_epilogue.metal").read_text(),
        input_names=["q_raw", "k_raw", "v_raw", "q_gain", "k_gain", "eps", "log2_base", "offset", "ctx_k", "ctx_v"],
        output_names=["q_out", "k_out", "v_out"],
        ensure_row_contiguous=False,
    )
    original = draft._attn
    validate = package["_verify_kernel_try"]
    eps = mx.array(draft.eps, mx.float32)
    log2_base = mx.array(math.log2(draft.theta), mx.float32)
    previous_position = None
    offset = None

    def attention(x, index, position):
        nonlocal previous_position, offset
        width = x.shape[0]
        keys, values = draft.k_ctx[index], draft.v_ctx[index]
        if (width not in (6, 8) or x.dtype != mx.bfloat16 or not isinstance(position, int)
                or keys is None or values is None):
            return original(x, index, position)

        keep = draft.window - width
        keys, values = keys[:, :, -keep:], values[:, :, -keep:]
        length = keys.shape[2]
        if (length == 0 or keys.shape != values.shape
                or keys.dtype != mx.bfloat16 or values.dtype != mx.bfloat16):
            return original(x, index, position)

        stem = stems[index]
        q = draft.mm(x, stem + "q_proj.weight")
        k = draft.mm(x, stem + "k_proj.weight")
        v = draft.mm(x, stem + "v_proj.weight")
        if previous_position != position:
            offset = mx.array(position, mx.int32)
            previous_position = position

        def joined():
            return kernel(
                inputs=[q, k, v, *gains[index], eps, log2_base, offset, keys, values],
                template=[("Rows", width)],
                grid=((5 * length + width * 25) * 32, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 20, width, 128), (1, 5, length + width, 128), (1, 5, length + width, 128)],
                output_dtypes=[mx.bfloat16] * 3,
            )

        outputs = validate("draft_qk_and_kv_append", (width,), joined, lambda: None)
        if outputs is None:
            return original(x, index, position)
        out = mx.fast.scaled_dot_product_attention(*outputs, scale=128 ** -0.5)
        return draft.mm(out.transpose(0, 2, 1, 3).reshape(width, 2560), stem + "o_proj.weight")

    draft._attn = attention
