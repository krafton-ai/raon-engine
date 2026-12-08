"""Reuse recurrent verify graphs while keeping the exact cache and routing operations."""
import mlx.core as mx

from adapters import model as adapter, verify_expert_reduce as expert
from adapters.verify_mhc_norm import bind_simd_mhc_norm, bind_tiled_expert_mhc


class RecurrentVerifier:
    def __init__(self, package, generator, offload, *, expert_major_down=False):
        self.package = package
        self.model = generator.model.model
        self.offload = offload
        self.expert_major_down = expert_major_down
        self.norm = bind_simd_mhc_norm(package) if expert_major_down else package["fused_mhc_norm"]
        self.state = package["_STATE"]
        self.blocks = {}
        self.groups = []
        self.warmed = set()
        self.steered_down = False
        self.steered_combined_gate = False
        self.combined_gate = None
        self.combined_widths = set()
        current = []
        for i, layer in enumerate(self.model.layers):
            if not layer.is_linear:
                if current:
                    self.groups.append(tuple(current))
                    current = []
                self.groups.append((i,))
            else:
                current.append(i)
        if current:
            self.groups.append(tuple(current))
        self.submit_dense_first = (
            expert_major_down and self.groups[0] == (0, 1, 2) and not self.model.layers[0].is_moe
            and mx.default_device() == mx.gpu
        )
        self.final = package["fused_final"]
        self.tile_routes = False
        if self.submit_dense_first:
            self.groups[:1] = [(0,), (1, 2)]
            tiled = bind_tiled_expert_mhc(package, self.norm, self.final)
            if tiled is not None:
                self.norm, self.final = tiled
                self.tile_routes = True

    def step(self, layer, cache, rows, branch, post, residual, mask, shape, parts, alpha):
        # Keep the same rounding and combine paths as the package's fused decoder.
        norm = self.norm
        rows, x, post, residual = norm(
            rows, branch, post, residual, layer.self_attn_raon_mhc,
            branch is not None, layer.input_layernorm,
        )
        branch = layer.self_attn(x.reshape(shape), mask, cache, fold_scale=True)
        scale = None
        if isinstance(branch, tuple):
            branch, scale = branch
        branch = branch.reshape(-1, shape[-1])
        if layer.is_moe and layer.moe.fusable() and not (alpha is not None and layer.steered):
            rows, x, post, residual, x32 = norm(
                rows, branch, post, residual, layer.mlp_raon_mhc, True,
                layer.post_attention_layernorm, with_f32=True, branch_scale=scale,
            )
            branch = parts(layer.moe, x.reshape(shape), x32.reshape(shape), defer_sum=self.expert_major_down)
        else:
            rows, x, post, residual = norm(
                rows, branch, post, residual, layer.mlp_raon_mhc, True,
                layer.post_attention_layernorm, branch_scale=scale,
            )
            x = x.reshape(shape)
            if layer.is_moe:
                direction = (layer.moe.reasoning_effort_steering
                             if layer.steered and alpha is not None and "reasoning_effort_steering" in layer.moe else None)
                if (self.steered_down and direction is not None and direction.dtype == mx.float32
                        and direction.shape == (shape[-1],) and alpha.size == 1 and alpha.dtype == mx.float32
                        and x.dtype == mx.bfloat16):
                    branch = parts(layer.moe, x, x, steering=(alpha, direction))
                else:
                    branch = self.package["_moe_combine"](*parts(layer.moe, x, x))
                    if direction is not None:
                        steered = branch.astype(mx.float32) + alpha * direction
                        branch = mx.where(alpha != 0, steered.astype(branch.dtype), branch)
            else:
                branch = layer.mlp(x)
            branch = branch.reshape(-1, shape[-1])
        return rows, branch, post, residual

    def metadata(self, layer):
        bank = self.offload.caches[layer]
        switch = bank.sw
        return bank.table_mx, bank.gate._bias32, switch.gate_up.global_scale, switch.down_proj.global_scale

    def parts(self, moe, x, x32, metadata, *, defer_sum, steering=None):
        bank = moe.switch_mlp._off
        slot_table, bias, gate_scale, down_scale = metadata
        args = adapter.route_verify_cached(self.package, moe.gate, x32, bias, slot_table, bank.dummy_mx)
        assert args is not None
        indices, slots, weights = args
        gu, dn = bank.sw.gate_up, bank.sw.down_proj
        width = x.shape[1]
        # At smaller widths the extra projection buffer is less effective than direct reduction.
        combine_steered = steering is not None and self.steered_combined_gate and width >= 6
        if (defer_sum or combine_steered) and width in self.combined_widths:
            direct = width < 4
            gates = self.combined_gate.project(moe, x, slots, gate_scale, direct=direct)
            if gates is not None:
                activated, common, plan = gates
                shared = self.combined_gate.shared_down(moe, common, width)
                epilogue = (shared, *steering) if steering is not None else None
                if direct:
                    routed = expert.down_reduce(
                        self.package["_QMV_HEADER"], activated, dn["weight"], dn["scales"], down_scale,
                        slots, None, weights, 4,
                    )
                    ones = mx.ones((*weights.shape[:-1], 1), mx.float32)
                    return (mx.expand_dims(routed, -2), ones, shared), indices
                from adapters.verify_expert_major_down import project_down
                projected = project_down(self.package["_QMV_HEADER"], activated, dn["weight"], dn["scales"],
                                         down_scale, plan, None, tile_routes=epilogue is None, packed_plan=True)
                if epilogue is not None:
                    return expert.steered_sum(projected, weights, epilogue), indices
                return (projected, weights, shared), indices
        epilogue = None
        if steering is not None:
            alpha, direction = steering
            epilogue = moe.shared_experts(x), alpha, direction
        previous = gu.global_scale, dn.global_scale
        try:
            gu.global_scale, dn.global_scale = gate_scale, down_scale
            result = expert.reduce_experts(self.package, moe.switch_mlp, x, slots, weights,
                                           fuse_activation=True, indexed_input=True, split_projection=True,
                                           defer_sum=defer_sum, tile_routes=self.tile_routes, epilogue=epilogue)
        finally:
            gu.global_scale, dn.global_scale = previous
        assert result is not None
        if epilogue is not None:
            return result, indices
        return (*result, moe.shared_experts(x)), indices

    def build_block(self, group):
        state = self.state
        steps = [self.model.layers[i] for i in group]
        cache_type = self.package["ArraysCache"]
        first = group[0] == 0

        def run(rows, intermediate, recurrent, metadata, effort):
            if first:
                branch = post = res = None
            else:
                branch, post, res = intermediate
            shaped = (1, rows.shape[0], rows.shape[-1])
            alpha = effort[0] if effort else None
            originals = state.signals, state.replays, state.taps
            state.signals, state.replays, state.taps = [], [], []
            next_states = []
            experts = []
            j = 0

            def parts(moe, x, x32, *, defer_sum=False, steering=None):
                nonlocal j
                result, ids = self.parts(moe, x, x32, metadata[j], defer_sum=defer_sum, steering=steering)
                j += 1
                experts.append(ids)
                return result

            try:
                for layer, prior in zip(steps, recurrent, strict=True):
                    cache = cache_type(2)
                    cache.cache = list(prior)
                    rows, branch, post, res = self.step(layer, cache, rows, branch, post, res, None, shaped, parts, alpha)
                    next_states.append(cache.cache)
                signals = [signal for signal, keep in state.signals if keep == 3]
                assert len(signals) == len(state.replays) == len(group)
                return (rows, (branch, post, res), next_states, experts, signals, state.replays,
                        [value for _, value in state.taps])
            finally:
                state.signals, state.replays, state.taps = originals

        return run

    def decode(self, h, cache, full_mask, alpha, *, warm=False):
        state, G = self.state, self.package
        shape = h.shape
        rows = mx.repeat(h[:, :, None], self.model.streams, axis=2).reshape(-1, self.model.streams, h.shape[-1])
        branch = post = res = None
        off = self.offload
        early = None
        if off.enable_retired_slot_reads and self.submit_dense_first and not warm and alpha is None:
            if off.retired_slot_reads is None:
                from adapters.verify_retired_slots import RetiredSlotReads
                off.retired_slot_reads = RetiredSlotReads(off)
            early = off.retired_slot_reads
        prior_routes = before_slot_write = None
        if not self.submit_dense_first:
            prior_routes, before_slot_write = off.collect_boundary_routes()

        def layer_metadata(i):
            # Earlier groups can run while this layer publishes reads and refreshes its routing inputs.
            off.update_layer_cache(i, prior_routes.get(i), before_slot_write)
            return self.metadata(i)

        def mla_parts(moe, x, x32, *, defer_sum=False, steering=None):
            metadata = layer_metadata(moe.switch_mlp._off.layer)
            result, ids = self.parts(moe, x, x32, metadata, defer_sum=defer_sum, steering=steering)
            off.stash[moe.switch_mlp._off.layer] = ids
            return result

        for group in self.groups:
            if self.submit_dense_first and group[0] == 1:
                # The first layer has no experts, so its work can be in flight during cache housekeeping.
                prior_routes, before_slot_write = off.collect_boundary_routes()
            if not self.model.layers[group[0]].is_linear:
                i, = group
                layer = self.model.layers[i]
                rows, branch, post, res = self.step(
                    layer, cache[i], rows, branch, post, res, full_mask, shape, mla_parts, alpha,
                )
                if early is None:
                    mx.async_eval(rows, branch, post, res)
                else:
                    early.submit((rows, branch, post, res), ((i, off.stash[i]),))
                continue
            block = self.blocks.get(group)
            if block is None:
                eager = self.build_block(group)
                block = self.blocks[group] = (eager, mx.compile(eager))
            indices = [i for i in group if self.model.layers[i].is_moe]
            input_cache = [cache[i].cache for i in group]
            intermediate = (branch, post, res) if group[0] else ()
            metadata = [layer_metadata(i) for i in indices]
            effort = (alpha,) if alpha is not None else ()
            eager, compiled = block
            run = eager if warm else compiled
            result = run(rows, intermediate, input_cache, metadata, effort)
            rows, (branch, post, res), snapshots, routes, signals, replays, taps = result
            for i, out in zip(group, snapshots, strict=True):
                cache[i].cache = list(out)
            for i, route in zip(indices, routes, strict=True):
                off.stash[i] = route
            state.signals.extend((signal, 3) for signal in signals)
            state.replays.extend(replays)
            selected = [i-1 for i in group if i-1 in G["DRAFT_TAP_LAYERS"]]
            state.taps.extend(zip(selected, taps, strict=True))
            # Keep GPU work in flight while Python prepares the next attention group.
            if early is None or not indices:
                mx.async_eval(rows, branch, post, res)
            else:
                early.submit((rows, branch, post, res), tuple(zip(indices, routes, strict=True)))

        if early is not None:
            assert early.scheduled.keys() == off.stash.keys()
        off.stash_all = mx.concatenate([v.reshape(-1) for v in off.stash.values()])
        mx.async_eval(off.stash_all)
        if isinstance(branch,tuple):
            output = self.final(rows, branch, post, res, self.model.norm).reshape(*shape)
        else:
            stream = G["MHC"].mix(rows, branch, post, res).reshape(*shape[:2], self.model.streams, shape[-1])
            output = self.model.norm(stream.astype(mx.float32).mean(axis=2).astype(h.dtype))
        off.record_verify_slot_reads(output)
        return output

    def _prepare_steered_down(self, gen):
        if not self.submit_dense_first or not getattr(gen.model, "reasoning_effort_enabled", False):
            return False

        # Validate both launch shapes before they can be traced by mx.compile.
        bank = self.offload.caches[self.offload.order[0]]
        down = bank.sw.down_proj
        header = self.package.get("_QMV_HEADER")
        if header is None or down.global_scale is None:
            return False
        inputs, outputs = down["weight"].shape[-1] * 8, down["weight"].shape[1]
        slots = mx.full((12,), bank.dummy, mx.uint32)
        order = mx.arange(12, dtype=mx.uint32)
        x = mx.zeros((12, 1, inputs), mx.bfloat16)
        weights = mx.zeros((1, 2, 6), mx.float32)
        shared = mx.zeros((1, 2, outputs), mx.bfloat16)
        alpha = mx.array([1.0], mx.float32)
        direction = mx.zeros((outputs,), mx.float32)
        args = (header, x, down["weight"], down["scales"], down.global_scale, slots, order, weights)
        try:
            mx.eval([expert.down_reduce(*args, channels, epilogue=(shared, alpha, direction))
                     for channels in (4, 8)])
        except (RuntimeError, ValueError):
            return False
        try:
            mx.eval(expert.steered_sum(mx.zeros((12, outputs), mx.bfloat16), weights,
                                       (shared, alpha, direction)))
        except (RuntimeError, ValueError):
            pass
        else:
            self.steered_combined_gate = True
        return True

    def install(self, gen, *, max_rows=8):
        self.steered_down = self._prepare_steered_down(gen)
        model = self.model
        required = ("GlobalScaledLinear", "SiTU", "_MLX_QMV_SRC", "_MR_SRC", "_QMV_HEADER")
        if self.tile_routes and all(name in self.package for name in required):
            from adapters.verify_combined_expert_gate import CombinedExpertGate
            self.combined_gate = CombinedExpertGate(self.package)
        original = model._decode_fusion
        outer = gen._verify

        def forward(h, cache, linear_mask, full_mask, alpha=None):
            width = h.shape[1]
            if (not 2 <= width <= max_rows or linear_mask is not None
                    or any(c.left_padding is not None or c.lengths is not None
                           for layer, c in zip(self.model.layers, cache, strict=True) if layer.is_linear)):
                return original(h, cache, linear_mask, full_mask, alpha)
            # Steering can select a different expert kernel at the same width.
            signature = width, alpha is not None
            warm = signature not in self.warmed
            result = self.decode(h, cache, full_mask, alpha, warm=warm)
            if warm:
                self.warmed.add(signature)
                if self.combined_gate is not None and width not in self.combined_widths:
                    sample = model.layers[self.offload.order[0]].moe
                    if self.combined_gate.warm_up(sample, width, h.dtype):
                        self.combined_widths.add(width)
            return result

        def verify(cache, tokens):
            object.__setattr__(model, "_decode_fusion", forward)
            try:
                return outer(cache, tokens)
            finally:
                object.__setattr__(model, "_decode_fusion", original)

        gen._verify = verify


def supports_compiled_verifier(generator, package, offload):
    """Check the model and cached weight layout before installing the compiled verifier."""
    model = generator.model.model
    recurrent = tuple(i for i, layer in enumerate(model.layers) if layer.is_linear)
    expected = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22)
    required = ("_STATE", "ArraysCache", "MHC", "DRAFT_TAP_LAYERS", "fused_mhc_norm",
                "fused_final", "_moe_combine", "_exact_enabled", "exact_router_logits")
    if (len(model.layers) != 25 or recurrent != expected or model.args.hidden_size != 2560
            or model.streams != 4 or not hasattr(model, "_decode_fusion")
            or any(k not in package for k in required)
            or not package["_exact_enabled"]()):
        return False
    for bank in offload.caches.values():
        switch = bank.sw
        if (bank.gate.weight.shape != (128, 2560) or bank.gate.weight.dtype != mx.bfloat16
                or switch.gate_up["weight"].shape[1:] != (2176, 320)
                or switch.down_proj["weight"].shape[1:] != (2560, 136)):
            return False
    return True
