"""Keep expert gate/up results in registers until the SiTU activation."""
from functools import lru_cache

import mlx.core as mx

from adapters.verify_expert_reduce import slot_pair_bits


@mx.compile
def _activation_values(bits, beta, linear_beta):
    values = bits.view(mx.bfloat16).astype(mx.float32)
    return (beta * mx.tanh(values / beta) * mx.sigmoid(values),
            linear_beta * mx.tanh(values / linear_beta))


@lru_cache(maxsize=4)
def _tables(beta, linear_beta):
    # The projection rounds to BF16 before SiTU. Use MLX to compute both
    # FP32 factors for every possible input bit pattern.
    bits = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    result = _activation_values(bits, beta, linear_beta)
    mx.eval(result)
    return result


_HEADER = r"""
template <uint Inputs, uint Outputs, uint Tile>
inline void activate_tile(
    const device bfloat16_t* input, const device uint32_t* packed, const device uint8_t* scales,
    const device float* global_scale, const device float* gate_table, const device float* up_table,
    device bfloat16_t* output, uint row, uint input_row, uint column, uint lane, uint expert) {
    constexpr uint WeightBytes = Inputs / 2;
    constexpr uint ScaleBytes = Inputs / 16;
    constexpr uint Step = 512;
    const size_t base = size_t(expert) * Outputs * 2 + column;
    const device uint8_t* w = (const device uint8_t*)packed + base * WeightBytes + lane * 8;
    const device uint8_t* s = scales + base * ScaleBytes + lane;
    const device bfloat16_t* x = input + input_row * Inputs + lane * 16;
    float sums[2][Tile] = {};
    for (uint offset = 0; offset < Inputs; offset += Step) {
        float values[16];
        load_vector<bfloat16_t, float, 16>(x, values);
        for (uint projection = 0; projection < 2; ++projection) {
            for (uint i = 0; i < Tile; ++i) {
                const uint c = projection * Outputs + i;
                const float factor = dequantize_scale<float, 16>(s[c * ScaleBytes]);
                sums[projection][i] += qdot<float, 16, 4>(w + c * WeightBytes, values, factor);
            }
        }
        w += Step / 2;
        s += Step / 16;
        x += Step;
    }
    const float scale = global_scale[expert] / (448.0f * 6.0f);
    for (uint i = 0; i < Tile; ++i) {
        const bfloat16_t up = bfloat16_t(simd_sum(sums[0][i]) * scale);
        const bfloat16_t gate = bfloat16_t(simd_sum(sums[1][i]) * scale);
        if (lane == 0) {
            const float a = gate_table[as_type<uint16_t>(gate)];
            const float u = up_table[as_type<uint16_t>(up)];
            output[row * Outputs + column + i] = bfloat16_t(a * u);
        }
    }
}
"""

_SOURCE = r"""
const uint first = threadgroup_position_in_grid.z;
EXPERT_GROUP
const uint col = threadgroup_position_in_grid.x * 2;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
if (expert + 1 == Experts) {
    if (lane < 2 && (paired || group == 0))
        output[(first + group) * Outputs + col + lane] = bfloat16_t(0);
    return;
}
if (paired) {
    const uint row = first + group;
    const uint input_row = IndexedInput ? row_ids[row] : row;
    activate_tile<Inputs, Outputs, 2>(input, packed, scales, global_scale, gate_table, up_table,
                                     output, row, input_row, col, lane, expert);
} else {
    const uint input_row = IndexedInput ? row_ids[first] : first;
    activate_tile<Inputs, Outputs, 1>(input, packed, scales, global_scale, gate_table, up_table,
                                     output, first, input_row, col + group, lane, expert);
}
"""

_SPLIT_HEADER = r"""
template<uint Inputs, uint Outputs>
inline void split_projections(
    const device bfloat16_t* input, const device uint32_t* packed, const device uint8_t* scales,
    const device float* global_scale, const device float* gate_table, const device float* up_table,
    device bfloat16_t* output, const device uint* row_ids, threadgroup ushort* results,
    uint first, uint column, uint expert, uint lane, uint projection) {
    constexpr uint WeightBytes = Inputs / 2;
    constexpr uint ScaleBytes = Inputs / 16;
    const size_t base = size_t(expert) * Outputs * 2 + projection * Outputs + column;
    const device uint8_t* w = (const device uint8_t*)packed + base * WeightBytes + lane * 8;
    const device uint8_t* s = scales + base * ScaleBytes + lane;
    const device bfloat16_t* a = input + row_ids[first] * Inputs + lane * 16;
    const device bfloat16_t* b = input + row_ids[first + 1] * Inputs + lane * 16;
    float sums[2][2] = {};
    // Each SIMD group owns one projection for both rows of the expert pair.
    for (uint offset = 0; offset < Inputs; offset += 512) {
        float x[2][16];
        load_vector<bfloat16_t, float, 16>(a + offset, x[0]);
        load_vector<bfloat16_t, float, 16>(b + offset, x[1]);
        for (uint c = 0; c < 2; ++c) {
            const float factor = dequantize_scale<float, 16>(s[c * ScaleBytes]);
            for (uint row = 0; row < 2; ++row)
                sums[c][row] += qdot<float, 16, 4>(w + c * WeightBytes, x[row], factor);
        }
        w += 256;
        s += 32;
    }
    const float scale = global_scale[expert] / (448.0f * 6.0f);
    for (uint c = 0; c < 2; ++c) {
        for (uint row = 0; row < 2; ++row) {
            const bfloat16_t value = bfloat16_t(simd_sum(sums[c][row]) * scale);
            if (lane == 0) results[projection * 4 + c * 2 + row] = as_type<ushort>(value);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (projection == 0 && lane < 4) {
        const uint c = lane / 2;
        const uint row = lane % 2;
        output[(first + row) * Outputs + column + c] =
            bfloat16_t(gate_table[results[4 + lane]] * up_table[results[lane]]);
    }
}
"""

_SPLIT_SOURCE = _SOURCE.replace(
    """if (paired) {
    const uint row = first + group;
    const uint input_row = IndexedInput ? row_ids[row] : row;
    activate_tile<Inputs, Outputs, 2>(input, packed, scales, global_scale, gate_table, up_table,
                                     output, row, input_row, col, lane, expert);""",
    """threadgroup ushort results[8];
if (paired) {
    split_projections<Inputs, Outputs>(input, packed, scales, global_scale, gate_table, up_table,
                                     output, row_ids, results, first, col, expert, lane, group);""",
)

_EXPERT_GROUP = r"""
const uint expert = ids[first];
uint start = first;
while (start > 0 && ids[start - 1] == expert) --start;
if ((first - start) & 1) return;
const bool paired = first + 1 < Pairs && ids[first + 1] == expert;
"""

_PACKED_EXPERT_GROUP = r"""
const uint entry = ids[first];
const uint width = (entry >> PairBits) & 3u;
if (width == 0u) return;
const uint expert = entry >> (PairBits + 5u);
const bool paired = width == 2u;
"""

_PACKED_SPLIT_SOURCE = (
    _SPLIT_SOURCE.replace("EXPERT_GROUP", _PACKED_EXPERT_GROUP)
    .replace("split_projections<Inputs, Outputs>", "split_projections<Inputs, Outputs, PairBits>")
    .replace("output, row_ids, results,", "output, ids, results,")
    .replace("IndexedInput ? row_ids[first] : first", "(ids[first] & ((1u << PairBits) - 1u)) / 6u")
)

_PACKED_SPLIT_HEADER = (
    _SPLIT_HEADER.replace("template<uint Inputs, uint Outputs>", "template<uint Inputs, uint Outputs, uint PairBits>")
    .replace("row_ids[first] * Inputs", "((row_ids[first] & ((1u << PairBits) - 1u)) / 6u) * Inputs")
    .replace("row_ids[first + 1] * Inputs", "((row_ids[first + 1] & ((1u << PairBits) - 1u)) / 6u) * Inputs")
)


@lru_cache(maxsize=2)
def _packed_kernel(header):
    return mx.fast.metal_kernel(
        name="raon_packed_gate_up", source=_PACKED_SPLIT_SOURCE,
        header="#define METAL_FUNC inline\n" + header + _HEADER + _PACKED_SPLIT_HEADER,
        input_names=["input", "packed", "scales", "global_scale", "ids", "gate_table", "up_table"],
        output_names=["output"],
    )


@lru_cache(maxsize=2)
def _kernel(header, split):
    return mx.fast.metal_kernel(
        name="raon_grouped_situ_split" if split else "raon_grouped_gate_up_situ_table",
        source=(_SPLIT_SOURCE if split else _SOURCE).replace("EXPERT_GROUP", _EXPERT_GROUP),
        header="#define METAL_FUNC inline\n" + header + _HEADER + (_SPLIT_HEADER if split else ""),
        input_names=["input", "packed", "scales", "global_scale", "ids", "gate_table", "up_table", "row_ids"],
        output_names=["output"],
    )


def _eligible(module, x, indices, sorted_indices, cache, verifying, *, indexed_input=False):
    weight = module["weight"]
    return (weight is cache.pool["gu_w"] and cache.dummy == weight.shape[0] - 1
            and weight.shape[1:] == (2176, 320) and module.mode == "nvfp4"
            and module.bits == 4 and module.group_size == 16 and module.global_scale is not None
            and "bias" not in module and module.get("biases") is None
            and x.dtype == mx.bfloat16 and x.shape[-1] == 2560 and 1 <= indices.size <= 144
            and (indexed_input or x.size // 2560 in (1, indices.size)) and (verifying or indices.size == 6)
            and (not sorted_indices or indices.size < 4 * weight.shape[0]))


def grouped_activation(package, switch, x, indices, *, row_ids=None, split_projection=False, packed_plan=False):
    if not all(name in package for name in ("SiTU", "_exact_enabled", "_MLX_QMV_SRC", "_verify_kernel_try")):
        return None
    cache, activation, gate = getattr(switch, "_off", None), switch.activation, switch.gate_up
    indexed = packed_plan or row_ids is not None
    split = indexed and split_projection
    expected_rows = indices.size // 6 if indexed else indices.size
    if (cache is None or x.size // 2560 != expected_rows or not isinstance(activation, package["SiTU"])
            or activation.linear_beta is None or not package["_exact_enabled"]()
            or not _eligible(gate, x, indices, True, cache, True, indexed_input=indexed)):
        return None
    w = gate["weight"]
    experts, outputs = w.shape[0], w.shape[1] // 2

    if packed_plan:
        return _packed_kernel(package["_MLX_QMV_SRC"])(
            inputs=[x, w, gate["scales"], gate.global_scale, indices,
                    *_tables(activation.beta, activation.linear_beta)],
            template=[("Inputs", 2560), ("Outputs", outputs), ("Experts", experts),
                      ("PairBits", slot_pair_bits(indices.size))],
            grid=(32 * outputs, 1, indices.size), threadgroup=(64, 1, 1),
            output_shapes=[(indices.size, outputs)], output_dtypes=[x.dtype],
        )[0]

    def product():
        return _kernel(package["_MLX_QMV_SRC"], split)(
            inputs=[x, w, gate["scales"], gate.global_scale, indices,
                    *_tables(activation.beta, activation.linear_beta), row_ids if indexed else indices],
            template=[("Inputs", 2560), ("Outputs", outputs), ("Experts", experts), ("Pairs", indices.size),
                      ("IndexedInput", indexed)],
            grid=(32 * outputs, 1, indices.size), threadgroup=(64, 1, 1),
            output_shapes=[(*indices.shape, 1, outputs)], output_dtypes=[x.dtype],
        )[0]

    if split:
        return package["_verify_kernel_try"](
            "grouped_situ_split", (experts, indices.size), product,
            lambda: grouped_activation(package, switch, x, indices, row_ids=row_ids),
        )
    return package["_verify_kernel_try"]("grouped_gate_up_situ", (experts, indices.size, indexed),
                                         product, lambda: None)


_SINGLE_SOURCE = r"""
const uint pair = threadgroup_position_in_grid.z;
const uint expert = ids[pair];
const uint col = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
if (expert + 1 == Experts) {
    if (lane == 0) output[pair * Outputs + col] = bfloat16_t(0);
    return;
}
activate_tile<Inputs, Outputs, 1>(input, packed, scales, global_scale, gate_table, up_table,
                                  output, pair, 0, col, lane, expert);
"""


@lru_cache(maxsize=1)
def _single_token_kernel(header):
    return mx.fast.metal_kernel(
        name="raon_routed_single_token_gate_up_situ", source=_SINGLE_SOURCE,
        header="#define METAL_FUNC inline\n" + header + _HEADER,
        input_names=["input", "packed", "scales", "global_scale", "ids", "gate_table", "up_table"],
        output_names=["output"],
    )


def single_token_activation(package, switch, x, indices):
    if not all(name in package for name in ("SiTU", "_exact_enabled", "_MLX_QMV_SRC", "_verify_kernel_try")):
        return None
    cache, activation, gate = getattr(switch, "_off", None), switch.activation, switch.gate_up
    if (cache is None or indices.size != 6 or x.size != 2560 or not isinstance(activation, package["SiTU"])
            or activation.linear_beta is None or not package["_exact_enabled"]()
            or not _eligible(gate, x, indices, False, cache, False)):
        return None
    w = gate["weight"]
    experts, outputs = w.shape[0], w.shape[1] // 2

    def product():
        return _single_token_kernel(package["_MLX_QMV_SRC"])(
            inputs=[x, w, gate["scales"], gate.global_scale, indices, *_tables(activation.beta, activation.linear_beta)],
            template=[("Inputs", 2560), ("Outputs", outputs), ("Experts", experts)],
            grid=(32 * outputs, 1, indices.size), threadgroup=(64, 1, 1),
            output_shapes=[(*indices.shape, 1, outputs)], output_dtypes=[x.dtype],
        )[0]

    return package["_verify_kernel_try"]("routed_single_token_gate_up_situ", (experts, outputs), product, lambda: None)
