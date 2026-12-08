"""Fuse routed expert down projection and weighted reduction during verification."""
from functools import lru_cache

import mlx.core as mx


SOURCE = r"""
constexpr uint Block = 256;
constexpr uint Steps = (Inputs - 1) / Block;
constexpr uint WeightBytes = Inputs / 2;
constexpr uint ScaleBytes = Inputs / 16;
const uint row = threadgroup_position_in_grid.y;
const uint col = threadgroup_position_in_grid.x * Channels;
const uint expert_rank = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint pair = row * 6 + expert_rank;
const uint routed = inverse[pair];
const uint expert = slots[routed];
const float route = mix[pair];
const int tail = clamp(int(Inputs - Steps * Block) - int(lane * 8), 0, 8);
threadgroup float contributions[6 * Channels];
if (route != 0.0f) {
    const device bfloat16_t* pos = x + routed * Inputs + lane * 8;
    const device uint8_t* w = (const device uint8_t*)packed
        + (size_t(expert) * Outputs + col) * WeightBytes + lane * 4;
    const device uint8_t* s = scales + (size_t(expert) * Outputs + col) * ScaleBytes + lane / 2;
    const float gs = global_scale[expert] / (448.0f * 6.0f);
    // Keep one eight-element activation tile live per lane, regardless of the input width.
    float sums[Channels] = {};
    for (uint step = 0; step <= Steps; ++step) {
        // Inputs is a multiple of 16, so the tail covers whole eight-element lanes.
        if (step == Steps && tail == 0) break;
        float input[8];
        for (int i = 0; i < 8; ++i) input[i] = float(pos[step * Block + i]);
        for (uint c = 0; c < Channels; ++c) {
            uint codes = *(const device uint*)(w + c * WeightBytes + step * (Block / 2));
            uint16_t words[2] = {uint16_t(codes), uint16_t(codes >> 16)};
            const float scale = raon_sc(s[c * ScaleBytes + step * (Block / 16)]);
            sums[c] += raon_qdot(words, input, scale);
        }
    }
    for (uint c = 0; c < Channels; ++c) {
        const float val = simd_sum(sums[c]);
        if (lane == 0) contributions[expert_rank * Channels + c] = float(bfloat16_t(val * gs)) * route;
    }
} else if (lane == 0) {
    for (uint c = 0; c < Channels; ++c) contributions[expert_rank * Channels + c] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (expert_rank == 0 && lane < Channels) {
    float out = 0.0f;
    for (uint e = 0; e < 6; ++e) out += contributions[e * Channels + lane];
    result[row * Outputs + col + lane] = bfloat16_t(out);
}
"""

_STEERED_STORE = r"""
    // Keep the routed reduction and the shared addition rounded separately.
    const bfloat16_t routed_out = bfloat16_t(out);
    bfloat16_t merged = bfloat16_t(float(routed_out) + float(shared[row * Outputs + col + lane]));
    if (alpha[0] != 0.0f) {
        #pragma METAL fp contract(off)
        const float adjustment = alpha[0] * float(direction[col + lane]);
        merged = bfloat16_t(float(merged) + adjustment);
    }
    result[row * Outputs + col + lane] = merged;
"""


@lru_cache(maxsize=1)
def _steered_kernel(header):
    return mx.fast.metal_kernel(
        name="raon_routed_down_projection_reduce_steered",
        source=SOURCE.replace("    result[row * Outputs + col + lane] = bfloat16_t(out);", _STEERED_STORE),
        header=header,
        input_names=["x", "packed", "scales", "global_scale", "slots", "inverse", "mix",
                     "shared", "alpha", "direction"], output_names=["result"],
    )


@lru_cache(maxsize=1)
def _steered_sum_kernel():
    return mx.fast.metal_kernel(
        name="raon_steered_expert_sum",
        source=r"""
#pragma METAL fp contract(off)
const uint index = thread_position_in_grid.x;
const uint row = index / Outputs;
const uint col = index % Outputs;
const uint lane = 0;
float out = 0.0f;
// Preserve route order and round each product before adding it.
for (uint e = 0; e < 6; ++e) {
    const uint pair = row * 6 + e;
    const float weight = mix[pair];
    out += weight == 0.0f ? 0.0f : float(projections[pair * Outputs + col]) * weight;
}
""" + _STEERED_STORE,
        input_names=["projections", "mix", "shared", "alpha", "direction"], output_names=["result"],
    )


def steered_sum(projections, weights, epilogue):
    outputs = projections.shape[-1]
    return _steered_sum_kernel()(
        inputs=[projections, weights, *epilogue],
        template=[("Outputs", outputs)], grid=(weights.size // 6 * outputs, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(*weights.shape[:-1], outputs)], output_dtypes=[mx.bfloat16],
    )[0]

_SLOT_PLAN = r"""
const uint pair = thread_position_in_threadgroup.x;
constexpr uint Span = 1u << PairBits;
threadgroup uint keys[Span];
// The original pair breaks ties and preserves the reduction's inverse order.
const uint key = pair < Pairs ? slots[pair] * Span + pair : 0xffffffffu;
keys[pair] = key;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (pair >= Pairs) return;
uint rank = 0;
for (uint j = 0; j < Pairs; ++j) rank += uint(keys[j] < key);
indices[rank] = key >> PairBits;
rows[rank] = pair / 6;
if (OriginalOrder) mapping[rank] = pair;
else mapping[pair] = rank;
"""


@lru_cache(maxsize=1)
def _slot_plan_kernel():
    return mx.fast.metal_kernel(name="raon_verify_slot_plan", source=_SLOT_PLAN,
                                input_names=["slots"], output_names=["indices", "rows", "mapping"])


def slot_pair_bits(pairs):
    return max(6, (pairs - 1).bit_length())


def _slot_plan(slots, *, original_order=False):
    pairs = slots.size
    pair_bits = slot_pair_bits(pairs)
    launch = (1 << pair_bits, 1, 1)
    return _slot_plan_kernel()(
        inputs=[slots], template=[("Pairs", pairs), ("PairBits", pair_bits), ("OriginalOrder", original_order)],
        grid=launch, threadgroup=launch, output_shapes=[(pairs,)] * 3, output_dtypes=[mx.uint32] * 3,
    )


_PACKED_SLOT_PLAN = r"""
// Low bits store the original pair; two gate and three down bits precede the expert.
constexpr uint Span = 1u << PairBits;
threadgroup uint keys[Span];
const uint pair = thread_position_in_threadgroup.x;
const bool active = pair < Pairs;
const uint key = active ? slots[pair] * Span + pair : 0xffffffffu;
keys[pair] = key;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!active) return;

const uint expert = key >> PairBits;
uint rank = 0;
uint earlier = 0;
uint later = 0;
for (uint j = 0; j < Pairs; ++j) {
    const uint other = keys[j];
    rank += uint(other < key);
    const bool same = (other >> PairBits) == expert;
    earlier += uint(same && other < key);
    later += uint(same && other > key);
}
const uint gate_width = (earlier % 2u == 0u) ? min(later + 1u, 2u) : 0u;
const uint down_width = (earlier % 4u == 0u) ? min(later + 1u, 4u) : 0u;
plan[rank] = (expert << (PairBits + 5u)) | (down_width << (PairBits + 2u)) | (gate_width << PairBits) | pair;
"""

@lru_cache(maxsize=1)
def _packed_slot_plan_kernel():
    return mx.fast.metal_kernel(name="raon_packed_expert_plan", source=_PACKED_SLOT_PLAN,
                                input_names=["slots"], output_names=["plan"])


def _packed_slot_plan(slots):
    pair_bits = slot_pair_bits(slots.size)
    launch = (1 << pair_bits, 1, 1)
    return _packed_slot_plan_kernel()(
        inputs=[slots], template=[("Pairs", slots.size), ("PairBits", pair_bits)],
        grid=launch, threadgroup=launch, output_shapes=[(slots.size,)], output_dtypes=[mx.uint32],
    )[0]


@lru_cache(maxsize=2)
def kernel(header, *, direct=False):
    name = "raon_routed_down_projection_reduce"
    source = SOURCE
    if direct:
        name += "_direct"
        source = source.replace("inverse[pair]", "pair")
    return mx.fast.metal_kernel(name=name, source=source, header=header,
                                 input_names=["x", "packed", "scales", "global_scale", "slots", "inverse", "mix"],
                                 output_names=["result"])


def down_reduce(header, x, w, s, gs, slots, inverse, weights, channels, *, epilogue=None):
    rows, k, out = weights.size // 6, x.shape[-1], w.shape[1]
    assert k % 16 == 0 and out % channels == 0 and k % 512 != 0
    launch = kernel(header, direct=inverse is None) if epilogue is None else _steered_kernel(header)
    extra = () if epilogue is None else epilogue
    slot_ids = slots.reshape(-1)
    position = slot_ids if inverse is None else inverse.reshape(-1)
    result, = launch(
        inputs=[x, w, s, gs, slot_ids, position, weights, *extra],
        template=[("Inputs", k), ("Outputs", out), ("Channels", channels)],
        grid=(32 * 6 * (out // channels), rows, 1), threadgroup=(32 * 6, 1, 1),
        output_shapes=[(*weights.shape[:-1], out)], output_dtypes=[x.dtype],
    )
    return result


def reduce_experts(package, switch, x, slots, weights, *, fuse_activation=False, indexed_input=False,
                   split_projection=False, defer_sum=False, tile_routes=False, epilogue=None):
    """Return a routed sum, or row-ordered projections for the next mHC kernel."""
    down = switch.down_proj
    packed = down["weight"]
    rows = x.size // x.shape[-1]
    if (not 2 <= rows <= 24 or x.dtype != mx.bfloat16 or slots.shape[-1] != 6
            or weights.dtype != mx.float32 or "_QMV_HEADER" not in package or packed.shape[1:] != (2560, 136)
            or down.mode != "nvfp4" or down.group_size != 16 or down.bits != 4
            or down.get("biases") is not None or "bias" in down or down.global_scale is None):
        return None
    activated = None
    if fuse_activation:
        from adapters.verify_grouped_activation import grouped_activation
        if indexed_input and slots.size == rows * 6:
            defer_sum = defer_sum and epilogue is None and 4 <= rows <= 24
            if (defer_sum and tile_routes and split_projection and slots.dtype == mx.uint32
                    and packed.shape[0] <= 1 << (27 - slot_pair_bits(slots.size))):
                plan = _packed_slot_plan(slots)
                activated = grouped_activation(package, switch, x, plan, split_projection=True, packed_plan=True)
                if activated is not None:
                    from adapters.verify_expert_major_down import project_down
                    projected = project_down(package["_QMV_HEADER"], activated, packed, down["scales"],
                                             down.global_scale, plan, None, tile_routes=True, packed_plan=True)
                    return projected, weights
            indices, row_ids, mapping = _slot_plan(slots, original_order=defer_sum)
            activated = grouped_activation(package, switch, x, indices, row_ids=row_ids,
                                           split_projection=split_projection)
            if defer_sum and activated is not None:
                from adapters.verify_expert_major_down import project_down
                projected = project_down(package["_QMV_HEADER"], activated, packed, down["scales"],
                                         down.global_scale, indices, mapping, tile_routes=tile_routes)
                if not tile_routes:
                    projected = projected.reshape(*weights.shape, packed.shape[1])
                return projected, weights
            inverse = mapping
    if activated is None:
        expanded = mx.expand_dims(x, (-2, -3))
        ordered, indices, inverse = package["_gather_sort"](expanded, mx.stop_gradient(slots))
        if fuse_activation:
            activated = grouped_activation(package, switch, ordered, indices)
        if activated is None:
            up, gate = mx.split(switch.gate_up(ordered, indices, sorted_indices=True), 2, axis=-1)
            activated = switch.activation(up, gate)
    routed = down_reduce(package["_QMV_HEADER"], activated, packed, down["scales"],
                         down.global_scale, indices, inverse, weights, 4 if rows < 6 else 8,
                         epilogue=epilogue)
    if epilogue is not None:
        return routed
    single = mx.ones((*weights.shape[:-1], 1), mx.float32)
    return mx.expand_dims(routed, -2), single


@lru_cache(maxsize=1)
def _single_token_down_kernel(header):
    return mx.fast.metal_kernel(
        name="raon_routed_single_token_down_reduce",
        source=SOURCE.replace("const uint routed = inverse[pair];", "const uint routed = pair;"),
        header=header, input_names=["x", "packed", "scales", "global_scale", "slots", "mix"],
        output_names=["result"],
    )


def single_token_down(package, down, activated, ids, weights):
    packed = down["weight"]
    if (activated.dtype != mx.bfloat16 or ids.size != 6 or weights.dtype != mx.float32
            or packed.shape[1:] != (2560, 136) or down.mode != "nvfp4"
            or down.bits != 4 or down.group_size != 16 or down.global_scale is None
            or down.get("biases") is not None or "bias" in down):
        return None

    def product():
        return _single_token_down_kernel(package["_QMV_HEADER"])(
            inputs=[activated, packed, down["scales"], down.global_scale, ids.reshape(-1), weights],
            template=[("Inputs", 1088), ("Outputs", 2560), ("Channels", 4)],
            grid=(32 * 6 * (2560 // 4), 1, 1), threadgroup=(32 * 6, 1, 1),
            output_shapes=[(*weights.shape[:-1], 2560)], output_dtypes=[activated.dtype],
        )[0]

    return package["_verify_kernel_try"]("routed_single_token_down_reduce", (packed.shape[0],), product, lambda: None)


def reduce_single_token(package, switch, x, slots, weights):
    """Keep the gate/up activation and the routed reduction in Metal for one token."""
    if x.size != x.shape[-1] or slots.size != 6 or package.get("_GATHER_SORT_MIN", 0) <= slots.size:
        return None
    if "_QMV_HEADER" not in package:
        return None
    from adapters.verify_grouped_activation import single_token_activation

    activated = single_token_activation(package, switch, x, slots)
    if activated is None:
        return None
    routed = single_token_down(package, switch.down_proj, activated, slots, weights)
    if routed is None:
        return None
    single = mx.ones((*weights.shape[:-1], 1), mx.float32)
    return mx.expand_dims(routed, -2), single
