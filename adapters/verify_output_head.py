"""Exact tiled MXFP8 verification scoring."""
from functools import lru_cache

import mlx.core as mx

_TILED_MXFP8_HEAD = r"""
const uint lane = thread_index_in_simdgroup;
const uint token = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
const device uint8_t* w = reinterpret_cast<const device uint8_t*>(weight) + token * 2560 + lane * 8;
const device uint8_t* s = scale + token * 80 + lane / 4;
const device bfloat16_t* row = input + lane * 8;
float acc[Rows] = {};
for (uint b = 0; b < 2560; b += 256) {
    float packed[8];
    deq_block<float, 8, 8>(w + b, packed);
    const float factor = dequantize_scale<float, 32>(s[b / 32]);
    for (uint r = 0; r < Rows; ++r) {
        float x[8];
        load_vector<bfloat16_t, float, 8>(row + r * 2560 + b, x);
        acc[r] += qdot_pre<float, 8, 8>(packed, x, factor);
    }
}
for (uint r = 0; r < Rows; ++r) {
    const float total = simd_sum(acc[r]);
    if (lane == 0) result[r * 259840 + token] = bfloat16_t(total);
}
"""


@lru_cache(maxsize=1)
def _tiled_mxfp8_head_kernel(header):
    return mx.fast.metal_kernel(
        name="raon_mxfp8_head_narrow_tile", source=_TILED_MXFP8_HEAD, header=header,
        input_names=["input", "weight", "scale"], output_names=["result"],
    )


def use_tiled_mxfp8_verify_head(package, model):
    """Keep row-exact MXFP8 scoring while sharing each weight tile across verification rows."""
    head = model.lm_head
    if (getattr(head, "mode", None) != "mxfp8" or head.group_size != 32 or head.bits != 8
            or "bias" in head or head.get("biases") is not None
            or head["weight"].shape != (259840, 640) or head["scales"].shape != (259840, 80)
            or any(name not in package for name in ("_MLX_QMV_SRC", "_MR_SRC", "_verify_kernel_try"))):
        return
    previous = package["_output_head"]
    weight, scales = head["weight"], head["scales"]
    header = "#define METAL_FUNC inline\n" + package["_MLX_QMV_SRC"] + package["_MR_SRC"]
    kernel = _tiled_mxfp8_head_kernel(header)
    wide_projection = package.get("exact_qmm_rows")

    def output(owner, hidden):
        rows = hidden.size // hidden.shape[-1]
        if (owner is not model or not package["_STATE"].verify
                or hidden.shape[-1] != 2560 or hidden.dtype != mx.bfloat16 or mx.default_device() != mx.gpu):
            return previous(owner, hidden)
        if 10 <= rows <= 24 and wide_projection is not None:
            return package["_verify_kernel_try"](
                "mxfp8_head_wide_tile", (rows, hidden.dtype),
                lambda: wide_projection(hidden, weight, scales, 32, 8, 4, 4),
                lambda: previous(owner, hidden),
            )
        if rows not in (5, 6):
            return previous(owner, hidden)

        def product():
            scores, = kernel(
                inputs=[hidden.reshape(rows, 2560), weight, scales], template=[("Rows", rows)],
                grid=(32 * weight.shape[0], 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, weight.shape[0])], output_dtypes=[hidden.dtype],
            )
            return scores.reshape(*hidden.shape[:-1], weight.shape[0])

        return package["_verify_kernel_try"](
            "mxfp8_head_narrow_tile", (rows, hidden.dtype), product, lambda: previous(owner, hidden),
        )

    package["_output_head"] = output
