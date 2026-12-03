"""Expert-major down projection for verification rows that share a cached expert."""
from functools import lru_cache

import mlx.core as mx


_PROJECTION = r"""
template<uint Rows, uint Inputs, uint Outputs>
inline void project_down(
    const device bfloat16_t* input, const device uint32_t* weight,
    const device uint8_t* scales, const device float* factor,
    const device uint32_t* original, device bfloat16_t* projections,
    uint expert, uint first, uint col, uint lane
) {
    constexpr uint Channels = 4;
    constexpr uint Block = 256;
    constexpr uint Steps = (Inputs - 1) / Block;
    constexpr uint WeightBytes = Inputs / 2;
    constexpr uint ScaleBytes = Inputs / 16;
    const device bfloat16_t* pos = input + first * Inputs + lane * 8;
    const device uint8_t* w = reinterpret_cast<const device uint8_t*>(weight)
        + (size_t(expert) * Outputs + col) * WeightBytes + lane * 4;
    const device uint8_t* s = scales + (size_t(expert) * Outputs + col) * ScaleBytes + lane / 2;
    const float scale = factor[expert] / (448.0f * 6.0f);
    const int tail = clamp(int(Inputs - Steps * Block) - int(lane * 8), 0, 8);
    float acc[Rows][Channels] = {};
    for (uint t = 0; t <= Steps; ++t) {
        if (t == Steps && tail == 0) break;
        float x[Rows][8];
        #pragma unroll
        for (uint r = 0; r < Rows; ++r)
            for (uint i = 0; i < 8; ++i) x[r][i] = float(pos[r * Inputs + t * Block + i]);
        #pragma unroll
        for (uint c = 0; c < Channels; ++c) {
            const uint packed = *(const device uint*)(w + c * WeightBytes + t * (Block / 2));
            uint16_t words[2] = {uint16_t(packed), uint16_t(packed >> 16)};
            const float local = raon_sc(s[c * ScaleBytes + t * (Block / 16)]);
            #pragma unroll
            for (uint r = 0; r < Rows; ++r) acc[r][c] += raon_qdot(words, x[r], local);
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r)
        for (uint c = 0; c < Channels; ++c) {
            const float total = simd_sum(acc[r][c]);
            if (lane == 0) projections[original[first + r] * Outputs + col + c] = bfloat16_t(total * scale);
        }
}
"""

_SOURCE = r"""
const uint first = threadgroup_position_in_grid.y;
const uint expert = slots[first];
uint begin = first;
while (begin && slots[begin - 1] == expert) --begin;
if ((first - begin) % 4 != 0) return;
const uint lane = thread_index_in_simdgroup;
const uint col = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
uint live = 1;
while (live < 4 && first + live < Pairs && slots[first + live] == expert) ++live;
switch (live) {
    case 1: project_down<1, Inputs, Outputs>(input, weight, scales, factor, original, projections, expert, first, col, lane); break;
    case 2: project_down<2, Inputs, Outputs>(input, weight, scales, factor, original, projections, expert, first, col, lane); break;
    case 3: project_down<3, Inputs, Outputs>(input, weight, scales, factor, original, projections, expert, first, col, lane); break;
    case 4: project_down<4, Inputs, Outputs>(input, weight, scales, factor, original, projections, expert, first, col, lane); break;
}
"""


@lru_cache(maxsize=1)
def _kernel(header):
    return mx.fast.metal_kernel(
        name="raon_verify_expert_major_down", source=_SOURCE, header=header + _PROJECTION,
        input_names=["input", "weight", "scales", "factor", "slots", "original"],
        output_names=["projections"],
    )


def project_down(header, x, weight, scales, factor, slots, original):
    """Store BF16 projections in route order for the existing mHC reduction."""
    pairs, outputs, inputs = slots.size, weight.shape[1], x.shape[-1]
    return _kernel(header)(
        inputs=[x, weight, scales, factor, slots, original],
        template=[("Inputs", inputs), ("Outputs", outputs), ("Pairs", pairs)],
        grid=(outputs * 8, pairs, 1), threadgroup=(64, 1, 1),
        output_shapes=[(pairs, outputs)], output_dtypes=[x.dtype],
    )[0]
