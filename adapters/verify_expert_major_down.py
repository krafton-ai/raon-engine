"""Expert-major down projection for verification rows that share a cached expert."""
from functools import lru_cache

import mlx.core as mx

from adapters.verify_expert_reduce import slot_pair_bits


ROUTE_TILE_CHANNELS = 32


_PROJECTION = r"""
template<uint Rows, uint Inputs, uint Outputs, uint OutputTile>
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
    const uint limit = Steps + uint(tail != 0);
    for (uint t = 0; t < limit; ++t) {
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
    for (uint r = 0; r < Rows; ++r) {
        vec<bfloat16_t, 4> values;
        #pragma unroll
        for (uint c = 0; c < Channels; ++c) {
            const float total = simd_sum(acc[r][c]);
            values[c] = bfloat16_t(total * scale);
        }
        if (lane == 0) {
            const uint pair = original[first + r];
            uint dst = pair * Outputs + col;
            if constexpr (OutputTile > 0) {
                dst = (pair / 6) * Outputs * 6
                    + (col / OutputTile) * 6 * OutputTile
                    + (pair % 6) * OutputTile + col % OutputTile;
            }
            *reinterpret_cast<device vec<bfloat16_t, 4>*>(projections + dst) = values;
        }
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
    case 1: project_down<1, Inputs, Outputs, OutputTile>(input, weight, scales, factor, original, projections, expert, first, col, lane); break;
    case 2: project_down<2, Inputs, Outputs, OutputTile>(input, weight, scales, factor, original, projections, expert, first, col, lane); break;
    case 3: project_down<3, Inputs, Outputs, OutputTile>(input, weight, scales, factor, original, projections, expert, first, col, lane); break;
    case 4: project_down<4, Inputs, Outputs, OutputTile>(input, weight, scales, factor, original, projections, expert, first, col, lane); break;
}
"""


@lru_cache(maxsize=2)
def _kernel(header, packed_plan):
    source, projection = _SOURCE, _PROJECTION
    inputs = ["input", "weight", "scales", "factor", "slots"]
    if packed_plan:
        begin = source.index("const uint expert = slots[first];")
        end = source.index("switch (live)")
        source = source[:begin] + """const uint entry = slots[first];
const uint expert = entry >> (PairBits + 5u);
const uint live = (entry >> (PairBits + 2u)) & 7u;
if (live == 0u) return;
const uint lane = thread_index_in_simdgroup;
const uint col = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
""" + source[end:]
        source = source.replace(", original, projections,", ", slots, projections,")
        begin_name = "template<uint Rows, uint Inputs, uint Outputs, uint OutputTile>"
        projection = projection.replace(begin_name, begin_name[:-1] + ", uint PairBits>")
        projection = projection.replace("const uint pair = original[first + r];",
                                        "const uint pair = original[first + r] & ((1u << PairBits) - 1u);")
        source = source.replace("Inputs, Outputs, OutputTile>", "Inputs, Outputs, OutputTile, PairBits>")
    else:
        inputs.append("original")
    return mx.fast.metal_kernel(
        name="raon_verify_packed_expert_major_down" if packed_plan else "raon_verify_expert_major_down",
        source=source, header=header + projection, input_names=inputs,
        output_names=["projections"],
    )


def project_down(header, x, weight, scales, factor, slots, original, *, tile_routes=False, packed_plan=False):
    """Store BF16 projections in the layout used by the following mHC reduction."""
    pairs, outputs, inputs = slots.size, weight.shape[1], x.shape[-1]
    tile = ROUTE_TILE_CHANNELS if tile_routes else 0
    shape = (pairs // 6, outputs // tile, 6, tile) if tile else (pairs, outputs)
    template = [("Inputs", inputs), ("Outputs", outputs), ("OutputTile", tile)]
    metadata = [slots] if packed_plan else [slots, original]
    if packed_plan:
        template.append(("PairBits", slot_pair_bits(pairs)))
    else:
        template.append(("Pairs", pairs))
    return _kernel(header, packed_plan)(
        inputs=[x, weight, scales, factor, *metadata], template=template,
        grid=(outputs * 8, pairs, 1), threadgroup=(64, 1, 1),
        output_shapes=[shape], output_dtypes=[x.dtype],
    )[0]
