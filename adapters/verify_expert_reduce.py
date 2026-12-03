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

_SLOT_PLAN = r"""
const uint pair = thread_position_in_threadgroup.x;
threadgroup uint keys[64];
// The original pair breaks ties and preserves the reduction's inverse order.
const uint key = pair < Pairs ? slots[pair] * 64 + pair : 0xffffffffu;
keys[pair] = key;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (pair >= Pairs) return;
uint rank = 0;
for (uint j = 0; j < Pairs; ++j) rank += uint(keys[j] < key);
indices[rank] = key / 64;
rows[rank] = pair / 6;
if (OriginalOrder) mapping[rank] = pair;
else mapping[pair] = rank;
"""


@lru_cache(maxsize=1)
def _slot_plan_kernel():
    return mx.fast.metal_kernel(name="raon_verify_slot_plan", source=_SLOT_PLAN,
                                input_names=["slots"], output_names=["indices", "rows", "mapping"])


def _slot_plan(slots, *, original_order=False):
    pairs = slots.size
    return _slot_plan_kernel()(inputs=[slots], template=[("Pairs", pairs), ("OriginalOrder", original_order)],
                               grid=(64, 1, 1),
                               threadgroup=(64, 1, 1), output_shapes=[(pairs,)] * 3, output_dtypes=[mx.uint32] * 3)


@lru_cache(maxsize=1)
def kernel(header):
    return mx.fast.metal_kernel(name="raon_routed_down_projection_reduce", source=SOURCE, header=header,
                                 input_names=["x", "packed", "scales", "global_scale", "slots", "inverse", "mix"],
                                 output_names=["result"])


def down_reduce(header, x, w, s, gs, slots, inverse, weights, channels):
    rows, k, out = weights.size // 6, x.shape[-1], w.shape[1]
    assert k % 16 == 0 and out % channels == 0 and k % 512 != 0
    result, = kernel(header)(
        inputs=[x, w, s, gs, slots.reshape(-1), inverse.reshape(-1), weights],
        template=[("Inputs", k), ("Outputs", out), ("Channels", channels)],
        grid=(32 * 6 * (out // channels), rows, 1), threadgroup=(32 * 6, 1, 1),
        output_shapes=[(*weights.shape[:-1], out)], output_dtypes=[x.dtype],
    )
    return result


def reduce_experts(package, switch, x, slots, weights, *, fuse_activation=False, indexed_input=False,
                   split_projection=False, defer_sum=False):
    """Return a routed sum, or row-ordered projections for the next mHC kernel."""
    down = switch.down_proj
    packed = down["weight"]
    rows = x.size // x.shape[-1]
    if (not 2 <= rows <= 8 or x.dtype != mx.bfloat16 or slots.shape[-1] != 6
            or weights.dtype != mx.float32 or "_QMV_HEADER" not in package or packed.shape[1:] != (2560, 136)
            or down.mode != "nvfp4" or down.group_size != 16 or down.bits != 4
            or down.get("biases") is not None or "bias" in down or down.global_scale is None):
        return None
    activated = None
    if fuse_activation:
        from adapters.verify_grouped_activation import grouped_activation
        if indexed_input and slots.size == rows * 6:
            defer_sum = defer_sum and 4 <= rows <= 8
            indices, row_ids, mapping = _slot_plan(slots, original_order=defer_sum)
            activated = grouped_activation(package, switch, x, indices, row_ids=row_ids,
                                           split_projection=split_projection)
            if defer_sum and activated is not None:
                from adapters.verify_expert_major_down import project_down
                projected = project_down(package["_QMV_HEADER"], activated, packed, down["scales"],
                                         down.global_scale, indices, mapping)
                return projected.reshape(*weights.shape, packed.shape[1]), weights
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
                         down.global_scale, indices, inverse, weights, 4 if rows < 6 else 8)
    single = mx.ones((*weights.shape[:-1], 1), mx.float32)
    return mx.expand_dims(routed, -2), single
