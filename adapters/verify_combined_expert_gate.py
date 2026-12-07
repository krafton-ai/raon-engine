"""Submit the routed and shared NVFP4 activation tiles in one verification dispatch."""

from functools import lru_cache

import mlx.core as mx

from adapters import verify_grouped_activation as routed
from adapters import verify_shared_activation as shared
from adapters.verify_expert_reduce import _packed_slot_plan, slot_pair_bits


_DIRECT_PAIRED_PROJECTION = (
    routed._SPLIT_HEADER.replace("split_projections", "split_direct_projections")
    .replace(" const device uint* row_ids,", "")
    .replace("uint first, uint column", "uint first, uint second, uint column")
    .replace("row_ids[first] * Inputs", "(first / 6u) * Inputs")
    .replace("row_ids[first + 1] * Inputs", "(second / 6u) * Inputs")
    .replace("first + row", "row == 0 ? first : second")
)

_DIRECT_PAIRED_GATE = r"""
const uint first = threadgroup_position_in_grid.z;
const uint expert = ids[first];
const uint col = threadgroup_position_in_grid.x * 2;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
if (expert + 1 == Experts) {
    if (lane == 0) output[first * Outputs + col + group] = bfloat16_t(0);
    return;
}
uint prior = 0;
for (uint i = 0; i < first; ++i) prior += uint(ids[i] == expert);
if (prior & 1u) return;
uint second = first + 1u;
while (second < Pairs && ids[second] != expert) ++second;
threadgroup ushort values[8];
if (second == Pairs) {
    activate_tile<Inputs, Outputs, 1>(input, packed, scales, global_scale, gate_table, up_table,
                                      output, first, first / 6u, col + group, lane, expert);
} else {
    split_direct_projections<Inputs, Outputs>(input, packed, scales, global_scale, gate_table,
                                              up_table, output, values, first, second, col, expert, lane, group);
}
"""


@lru_cache(maxsize=3)
def _kernel(header, *, single=False, direct=False):
    shared_source = (
        shared._SHARED_PROJECTION.replace("reinterpret_cast<const device uint8_t*>(weight)",
                                          "reinterpret_cast<const device uint8_t*>(shared_weight)")
        .replace("factors = scales", "factors = shared_scales")
        .replace("global_scale[", "shared_factor[")
        .replace("output[", "shared_result[")
    )
    routed_source = routed._SINGLE_SOURCE if single else routed._PACKED_SPLIT_SOURCE
    if direct:
        routed_source = _DIRECT_PAIRED_GATE
    # The slot count affects only the padding check. Use the existing scalar
    # so layers with different cache capacities can share a compiled kernel.
    routed_source = (
        routed_source.replace("output", "routed_result")
        .replace("expert + 1 == Experts", "expert == dummy_slot")
    )
    # A final depth slice uses the shared expert's original two SIMD groups.
    source = (
        "if (threadgroup_position_in_grid.z == Pairs) {\n"
        + shared_source + "} else {\n" + routed_source + "}\n"
    )
    name = "raon_single_shared_and_routed_gate" if single else "raon_verify_shared_and_routed_gate"
    return mx.fast.metal_kernel(
        name=name + ("_direct" if direct else ""),
        source=source,
        header=header + routed._HEADER + (_DIRECT_PAIRED_PROJECTION if direct else routed._PACKED_SPLIT_HEADER),
        input_names=["input", "packed", "scales", "global_scale", "ids", "gate_table", "up_table",
                     "shared_weight", "shared_scales", "shared_factor", "dummy_slot"],
        output_names=["routed_result", "shared_result"],
    )


class CombinedExpertGate:
    def __init__(self, package, *, single=False):
        self.package = package
        self.header = "#define METAL_FUNC inline\n" + package["_MLX_QMV_SRC"] + package["_MR_SRC"]
        self.kernel = _kernel(self.header, single=single)
        self.down_kernel = shared._shared_down_kernel(self.header)
        self.layer_inputs = {}

    def _prepare_inputs(self, moe, x, slots):
        switch, common = moe.switch_mlp, moe.shared_experts
        gate, down = switch.gate_up, common.down_proj
        activation, shared_activation = switch.activation, common.activation
        if (x.ndim != 3 or x.shape[0] != 1 or slots.dtype != mx.uint32
                or slots.size != 6 * x.shape[1] or not self.package["_exact_enabled"]()
                or common.training or not isinstance(activation, self.package["SiTU"])
                or not isinstance(shared_activation, self.package["SiTU"]) or activation.linear_beta is None
                or (activation.beta, activation.linear_beta) != (shared_activation.beta, shared_activation.linear_beta)
                or not routed._eligible(gate, x, slots, True, switch._off, True, indexed_input=True)
                or not isinstance(down, self.package["GlobalScaledLinear"])
                or down["weight"].shape != (2560, 136) or down["scales"].shape != (2560, 68)
                or "_raon_merged" not in common.__dict__):
            return None
        # The ordinary warm-up has already created the merged shared weights.
        merged = common.__dict__["_raon_merged"]
        if (merged is None or merged[2] is not None or merged[3] is None
                or merged[4:7] != (16, 4, "nvfp4") or merged[0].shape != (2176, 320)
                or merged[1].shape != (2176, 160) or merged[3].shape != (2176,)):
            return None
        weight, scales, _, shared_factor, *_ = merged
        tables = routed._tables(activation.beta, activation.linear_beta)
        return gate["weight"], gate["scales"], weight, scales, shared_factor, tables

    def _prepared_inputs(self, moe, x, slots):
        layer = moe.switch_mlp._off.layer
        try:
            prepared = self.layer_inputs[layer]
        except KeyError:
            prepared = self._prepare_inputs(moe, x, slots)
            # Some layers materialize their merged shared weights on the first call.
            if prepared is not None:
                self.layer_inputs[layer] = prepared
        return prepared

    def project(self, moe, x, slots, gate_scale, *, direct=False):
        prepared = self._prepared_inputs(moe, x, slots)
        if prepared is None or x.dtype != mx.bfloat16:
            return None
        bank = moe.switch_mlp._off
        packed, factors, weight, scales, shared_factor, tables = prepared
        pairs, rows = slots.size, x.shape[1]
        plan = slots if direct else _packed_slot_plan(slots)
        launch = _kernel(self.header, direct=True) if direct else self.kernel
        activated, common_hidden = launch(
            inputs=[x, packed, factors, gate_scale, plan, *tables,
                    weight, scales, shared_factor, bank.dummy_mx],
            template=[("Inputs", 2560), ("Outputs", 1088),
                      ("Pairs", pairs), ("PairBits", slot_pair_bits(pairs)),
                      ("Rows", rows), ("Width", 1088), ("Groups", 2), ("Tile", 1)],
            grid=(32 * 1088, 1, pairs + 1), threadgroup=(64, 1, 1),
            output_shapes=[(pairs, 1088), (1, rows, 1088)], output_dtypes=[x.dtype, x.dtype],
        )
        return activated, common_hidden, plan

    def warm_up(self, moe, rows, dtype):
        bank = moe.switch_mlp._off
        slots = mx.broadcast_to(bank.dummy_mx, (1, rows, 6))
        x = mx.zeros((1, rows, 2560), dtype)
        try:
            result = self.project(moe, x, slots, bank.sw.gate_up.global_scale, direct=rows < 4)
            if result is None:
                return False
            _, common_hidden, _ = result
            mx.eval(result, self.shared_down(moe, common_hidden, rows))
        except (RuntimeError, ValueError):
            return False
        return True

    def shared_down(self, moe, hidden, rows):
        return shared._shared_down(self.down_kernel, moe.shared_experts.down_proj, hidden, rows)


class CombinedSingleExpertGate(CombinedExpertGate):
    def __init__(self, package):
        super().__init__(package, single=True)

    def project(self, moe, x, slots, weights):
        package = self.package
        if (x.shape != (1, 1, 2560) or x.dtype != mx.bfloat16 or slots.size != 6
                or package.get("_GATHER_SORT_MIN", 0) <= 6 or "_QMV_HEADER" not in package):
            return None
        prepared = self._prepared_inputs(moe, x, slots)
        if prepared is None:
            return None
        packed, factors, weight, scales, shared_factor, tables = prepared
        switch = moe.switch_mlp

        def launch():
            return self.kernel(
                inputs=[x, packed, factors, switch.gate_up.global_scale, slots, *tables,
                        weight, scales, shared_factor, switch._off.dummy_mx],
                template=[("Inputs", 2560), ("Outputs", 1088),
                          ("Pairs", 6), ("Rows", 1), ("Width", 1088), ("Groups", 2), ("Tile", 1)],
                grid=(32 * 1088, 1, 7), threadgroup=(64, 1, 1),
                output_shapes=[(*slots.shape, 1, 1088), (1, 1, 1088)], output_dtypes=[x.dtype, x.dtype],
            )

        result = package["_verify_kernel_try"](
            "single_shared_and_routed_gate", (packed.shape[0],), launch, lambda: None,
        )
        if result is None:
            return None
        activated, common_hidden = result
        from adapters.verify_expert_reduce import single_token_down
        projected = single_token_down(package, switch.down_proj, activated, slots, weights)
        if projected is None:
            return None
        common = package["_verify_kernel_try"](
            "shared_down_scale", (1, x.dtype), lambda: self.shared_down(moe, common_hidden, 1),
            lambda: moe.shared_experts.down_proj(common_hidden),
        )
        return mx.expand_dims(projected, -2), mx.ones((*weights.shape[:-1], 1), mx.float32), common
