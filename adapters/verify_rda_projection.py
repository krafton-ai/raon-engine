"""Split NVFP4 RDA projections across GPU SIMD groups without changing their reductions."""
from functools import lru_cache

import mlx.core as mx


_INPUT_GROUPS = {2: 5, 3: 2, 5: 5, 6: 8, 7: 5, 8: 5}
_OUTPUT_GROUPS = {2: 5, 3: 5, 5: 8, 6: 8, 7: 8, 8: 8}

_SOURCE = r"""
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.y * Columns;
constexpr uint Block = 512;
constexpr uint Blocks = Inputs / Block;
// Preserve each lane and block contribution until the ordered reduction.
threadgroup float inner[Blocks][Rows][Columns][32];
threadgroup float factors[Blocks][Columns][32];
for (uint b = group; b < Blocks; b += Groups) {
    const uint block = b * Block;
    float weights[Columns][16];
    for (uint c = 0; c < Columns; ++c) {
        const uint col = first + c;
        const device uint8_t* part = reinterpret_cast<const device uint8_t*>(codes)
            + col * (Inputs / 2) + block / 2 + lane * 8;
        deq_block<float, 16, 4>(part, weights[c]);
        factors[b][c][lane] = dequantize_scale<float, 16>(scales[col * (Inputs / 16) + block / 16 + lane]);
    }
    for (uint r = 0; r < Rows; ++r) {
        float values[16];
        load_vector<bfloat16_t, float, 16>(x + r * Inputs + block + lane * 16, values);
        for (uint c = 0; c < Columns; ++c)
            inner[b][r][c][lane] = qdot_pre<float, 16, 4>(weights[c], values, 1.0f);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = group; r < Rows; r += Groups) {
    for (uint c = 0; c < Columns; ++c) {
        float sum = 0.0f;
        #pragma unroll
        for (uint b = 0; b < Blocks; ++b) {
            float f = factors[b][c][lane], v = inner[b][r][c][lane];
            sum = raon_unfused_sum(sum, f, v);
        }
        const float reduced = simd_sum(sum);
        if (lane == 0) out[r * Outputs + first + c] = bfloat16_t(reduced);
    }
}
"""

_UNFUSED = r"""
// The existing dot rounds the block's scaled sum before adding it to the accumulator.
inline float raon_unfused_sum(float total, float scale, float value) {
    #pragma clang fp contract(off) reassociate(off)
    return total + scale * value;
}
"""


@lru_cache(maxsize=1)
def _kernel(header):
    return mx.fast.metal_kernel(
        name="raon_rda_split_projection", source=_SOURCE, header=header + _UNFUSED,
        input_names=["x", "codes", "scales"], output_names=["out"],
    )


def setup_split_rda_projection(package):
    """Use the M4 Max tile choices only on the device where they were measured."""
    required = ("_MLX_QMV_SRC", "_MR_SRC", "_verify_kernel_try")
    if (mx.default_device() != mx.gpu
            or mx.device_info().get("device_name") != "Apple M4 Max"
            or any(k not in package for k in required)):
        return None

    header = "#define METAL_FUNC inline\n" + package["_MLX_QMV_SRC"] + package["_MR_SRC"]

    def project(x, weight, scales):
        rows, inputs = x.shape[1:]
        outputs = weight.shape[0]
        if (inputs, outputs) == (2560, 20688):
            groups = _INPUT_GROUPS.get(rows)
        elif (inputs, outputs) == (5120, 2560):
            groups = _OUTPUT_GROUPS.get(rows)
        else:
            return None
        if (groups is None or x.dtype != mx.bfloat16 or weight.dtype != mx.uint32
                or scales.dtype != mx.uint8 or weight.shape != (outputs, inputs // 8)
                or scales.shape != (outputs, inputs // 16)):
            return None

        def run():
            return _kernel(header)(
                inputs=[x, weight, scales],
                template=[("Rows", rows), ("Inputs", inputs), ("Outputs", outputs),
                          ("Columns", 2), ("Groups", groups)],
                grid=(32, groups * outputs // 2, 1), threadgroup=(32, groups, 1),
                output_shapes=[(1, rows, outputs)], output_dtypes=[mx.bfloat16],
            )[0]

        return package["_verify_kernel_try"](
            "verify_rda_split_projection", (rows, inputs, outputs, groups), run, lambda: None,
        )

    return project
