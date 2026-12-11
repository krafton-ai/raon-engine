"""Expert offload for Raon-1 mini (MLX): the routed experts stay on disk (read from the model files; see store.py) and
each MoE layer keeps a fixed number of them in memory slots (LRU), the number per layer set by a plan per cache size.

Decode (one token per call, "turbo"): no CPU stop inside a token. Each layer maps expert -> slot with a GPU table; an
expert that is not cached maps to an all-zero slot and gets weight 0 (the kept weights are scaled back to their sum).
After the token, the CPU reads all layers' ids, updates LRU and starts background reads of the missed experts; they
are published one token later (fixed lag, so outputs are deterministic) while the GPU computes the next token.
Cached experts get a bonus `beta` on the router's selection score (turbo_beta()).

Prompts (every call with more than one token) use the exact experts, so the outputs are the model's. Two ways
(prompt_mode):
- pool (default): the (token, expert) pairs whose expert is cached are computed in place on the cache slots; the
  uncached experts are read from disk POOL_ROUND at a time into a small buffer and their pairs computed and written
  into place. While a layer computes, the next layer's likely uncached experts (guessed with the next router from
  this layer's input) are read ahead into one of two buffers of POOL_PREFETCH experts. No buffers of all experts.
  Every sub-batch runs the expert kernel the model would pick for the whole prompt, so the outputs are the same bits
  as scratch. Offload(prefetch=0) turns the read-ahead off (same outputs, about 0.15 GB less memory, slower prompts).
- scratch: per layer, the experts the prompt uses are copied from the cache or read from disk into a scratch
  buffer of all experts and computed there, while the next layer's likely experts are read into a second one.
  About 0.9 GB more memory than pool; faster on long prompts.
On a cold start, free cache slots are filled with the prompt's most used experts. Families with PROMPT_ADMIT_ROWS
(affine MoE models; not Raon-1 mini) also give the cache the experts of each prompt call's last rows as decode tokens
would: in order of last use they become the most recently used, the uncached ones copied in from the scratch buffer
over the least recently used. Most experts the first answer tokens miss are ones the prompt's end used; without this
they start on a cache that holds the previous answer's experts. Only the last rows: the experts of a whole long prompt
would push out the ones the answer needs.

The model specifics come from the adapter passed in (Raon-1 mini: adapters/raon.py; MoE models with affine experts:
adapters/affine_moe.py and its family modules, which patch their own MoE calls and use decode_layer/prompt_layer
below; prompt mode scratch only; any cache size, split by the family's plan for the sizes it has one for, else evenly)."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
import numpy as np
import mlx.core as mx

from adapters.raon_pool import POOL_PACKAGE_NAMES, expert_pairs, kernel_class, supports_pool
from store import PackageStore, byte_views

PROMPT_MODES = ("scratch", "pool")
POOL_PREFETCH = 16  # pool: experts read ahead for the next layer (two buffers of this many)
POOL_ROUND = 16  # prompt_mode pool: uncached experts read from disk per round (two buffers of this many + a zero row)
SCRATCH_GUESS_K = 4  # prompt_mode scratch: guessed experts per token read ahead for the next layer
COPY_THREADS = 4  # prompt_mode scratch: threads copying cached experts into the scratch buffer
CACHE_SPLITS = ("plan", "even")


def turbo_beta(budget_gib, store):
    """turbo's default cache bonus: 0.1, or 0.2 when the cache holds less than 40% of all routed experts (on an SSD
    the larger bonus reads fewer experts per token, which there is both faster and closer to the model)."""
    total = len(store.layers) * store.n_experts * store.record_bytes
    return 0.1 if budget_gib * 2**30 >= 0.4 * total else 0.2


def layer_caps(budget_gib, n_layers, n_exp, record_bytes, plans, even=False, any_size=False, plan_for=None):
    """Cache slots per MoE layer for a cache size in whole GiB that has a plan (adapter.TURBO_CACHE_PLANS); even: the
    plan's total spread evenly over the layers instead. any_size (models without fixed sizes): any size, spread evenly
    (at most all experts of a layer), or by the plan for this size when there is one and the model is the one the
    plans were made for (plan_for = (MoE layers, experts per layer, record bytes)) and even is not set."""
    if any_size or not plans:
        slots = min(int(budget_gib * 2**30 // record_bytes), n_layers * n_exp)
        caps = plans.get(budget_gib) if plans and not even and plan_for == (n_layers, n_exp, record_bytes) else None
        if caps is not None and len(caps) == n_layers and sum(caps) == slots and max(caps) <= n_exp:
            return list(caps)
        return [slots // n_layers + (1 if j < slots % n_layers else 0) for j in range(n_layers)]
    if budget_gib not in plans:
        raise ValueError(f"expert cache size must be one of {', '.join(map(str, sorted(plans)))} GiB, got {budget_gib}")
    caps = list(plans[budget_gib])
    slots = int(budget_gib * 2**30 // record_bytes)
    if len(caps) != n_layers or sum(caps) != slots or max(caps) > n_exp:
        raise ValueError(f"the {budget_gib} GiB cache plan does not fit this model ({n_layers} MoE layers, {slots} slots)")
    if even:
        caps = [slots // n_layers + (1 if j < slots % n_layers else 0) for j in range(n_layers)]
    return caps


def cache_range(store, top_k):
    """(smallest, largest) expert cache in GiB of a model without cache plans: top_k slots in every MoE layer, all
    its experts."""
    layer = len(store.layers) * store.record_bytes / 2**30
    return top_k * layer, store.n_experts * layer


@mx.compile
def _turbo_map(table, indices, weights, dummy):
    """turbo: expert -> slot, uncached experts dropped and the kept weights scaled back to the original sum."""
    ids = table[indices]
    keep = (ids != dummy).astype(mx.float32)
    kw = weights * keep
    ksum = kw.sum(-1, keepdims=True)
    return ids, mx.where(ksum > 0, kw * (weights.sum(-1, keepdims=True) / mx.maximum(ksum, 1e-30)), 0.0)


def numpy_views(arrays, keys):
    """Zero-copy CPU views of evaluated slot arrays, in `keys` order. BF16 arrays through a 16-bit integer view of the
    same buffer (numpy has no bfloat16)."""
    out = {}
    for k in keys:
        a = arrays[k]
        if a.dtype == mx.bfloat16:
            a = a.view(mx.uint16)
            mx.eval(a)
        out[k] = np.array(a, copy=False)
    return out


def _copy_rows(dst, src, pairs):
    """dst[k][e] = src[k][slot] for (e, slot) in pairs (numpy releases the GIL for these copies)."""
    for e, s in pairs:
        for k in dst:
            dst[k][e] = src[k][s]


def _chunks(items, n):
    """items in at most n nearly equal contiguous parts (no empty parts)."""
    n = max(1, min(n, len(items)))
    q, r = divmod(len(items), n)
    out, i = [], 0
    for j in range(n):
        m = q + (1 if j < r else 0)
        if m:
            out.append(items[i:i + m])
        i += m
    return out


def _recent(ids):
    """The distinct experts of a prompt's router ids (flat, in row order) in order of last use, the most recent last."""
    u, i = np.unique(ids[::-1], return_index=True)
    return u[np.argsort(-i, kind="stable")].tolist()


class LayerCache:
    """Slots of one MoE layer. Slot `cap` stays all zero: experts that are not cached point there (turbo)."""

    def __init__(self, owner, layer, cap, store, sw, gate, beta):
        self.owner = owner  # the Offload this layer belongs to (the patched model classes find it here)
        self.layer, self.cap, self.store, self.sw, self.gate, self.beta = layer, cap, store, sw, gate, beta
        self.ad = adapter = owner.ad
        self.bias = adapter.correction_bias(gate)
        self.slot = OrderedDict()  # expert -> slot, least recently used first
        self.free = list(range(cap))[::-1]
        self.dummy = cap
        self.dummy_mx = mx.array(cap, mx.uint32)
        self.table = np.full(store.n_experts, cap, np.int32)  # expert -> slot as the GPU sees it (turbo)
        self.inflight, self.futs = {}, []  # turbo: reads started at the last token boundary
        self.hits = self.access = self.dropped = 0
        n = cap + 1
        n_model = adapter.n_experts_of(sw)
        if n_model != (store.n_experts, store.n_experts):
            raise ValueError(f"layer {layer}: the model has {n_model[0]} experts, the model files {store.n_experts}")
        self.pool = adapter.slot_arrays(sw, n)
        mx.eval(*self.pool.values())
        slot_bytes = sum(a[0].nbytes for a in self.pool.values())
        if slot_bytes != store.record_bytes:
            raise ValueError(f"layer {layer}: one expert is {slot_bytes} bytes in the model, {store.record_bytes} in the "
                             "model files")
        self.np = numpy_views(self.pool, store.keys)  # zero-copy CPU views of the pool
        self.gs = dict(gu=np.zeros(n, np.float32), dn=np.zeros(n, np.float32)) if store.gs_gate_up is not None else None
        self.gs_dirty = self.bias_dirty = self.table_dirty = True

    def _place(self, e, s):
        self.slot[e] = s
        self.table[e] = s
        if self.gs is not None:
            self.gs["gu"][s] = self.store.gs_gate_up[self.layer][e]
            self.gs["dn"][s] = self.store.gs_down[self.layer][e]
        self.gs_dirty = self.bias_dirty = self.table_dirty = True

    def _take(self, protect):
        """A free slot, else the least recently used expert's slot (not one in `protect`); None if none."""
        if self.free:
            return self.free.pop()
        v = next((x for x in self.slot if x not in protect), None)
        if v is None:
            return None
        self.table[v] = self.dummy
        self.bias_dirty = self.table_dirty = True
        return self.slot.pop(v)

    # decode
    def publish(self):
        """Wait for the reads started at the previous token boundary and make them visible."""
        if not self.futs and not self.inflight:
            return
        wait(self.futs)
        for f in self.futs:
            f.result()
        self.futs = []
        for e, s in self.inflight.items():
            self._place(e, s)
        self.inflight = {}

    def account(self, ids, before_slot_write=None):
        """A finished token's expert ids: hits, LRU order, background reads of the misses (into free/evicted slots)."""
        self.access += len(ids)
        miss = []
        seen = set(self.inflight)
        for e in ids:
            if e in self.slot:
                self.hits += 1
                self.slot.move_to_end(e)
            else:
                self.dropped += 1
                if e not in seen:
                    miss.append(e)
                    seen.add(e)
        jobs = []
        protect = set(ids) if miss else None
        for e in miss[: self.cap]:
            s = self._take(protect)
            if s is None:
                break
            self.inflight[e] = s
            jobs.append((e, byte_views(self.np, s)))
        if jobs and before_slot_write is not None:
            before_slot_write()
        self.futs = self.store.submit_experts(self.layer, jobs)

    def fill_free(self, counts, buf_np):
        """Cold start: copy the prompt's most used experts (already in the scratch buffer) into free slots."""
        order = [int(e) for e in np.argsort(-counts, kind="stable") if counts[e] > 0 and int(e) not in self.slot]
        for e in order[: len(self.free)]:
            s = self.free.pop()
            for k in self.np:
                self.np[k][s] = buf_np[k][e]
            self._place(e, s)

    def admit(self, experts, buf_np, copier):
        """Prompt (PROMPT_ADMIT_ROWS): `experts` (most recent last, the last cap of them) become the most recently
        used; the uncached ones are copied from buf_np (row = expert id) into free slots or over the least recently
        used."""
        experts = experts[-self.cap:]
        protect, copies = set(experts), []
        for e in experts:
            if e in self.slot:
                self.slot.move_to_end(e)
                continue
            s = self._take(protect)
            copies.append((s, e))
            self._place(e, s)
        wait([copier.submit(_copy_rows, self.np, buf_np, part) for part in _chunks(copies, COPY_THREADS)])

    def install(self):
        if self.gs_dirty and self.gs is not None:
            self.ad.install_experts(self.sw, self.pool, mx.array(self.gs["gu"]), mx.array(self.gs["dn"]))
            self.gs_dirty = False
        else:
            self.ad.install_experts(self.sw, self.pool)
            self.gs_dirty = False

    def refresh(self):
        """Push slot weights, global scales, the GPU table and the cache bonus (beta) to the model."""
        if self.table_dirty:
            self.table_mx = mx.array(self.table.astype(np.uint32))
            self.table_dirty = False
        # Prompt scratch paths mark the scales dirty before temporarily replacing the slot arrays.
        if self.gs_dirty:
            self.install()
        if self.bias_dirty:
            b = self.bias.copy()
            if self.beta:
                b[list(self.slot)] += self.beta
            object.__setattr__(self.gate, "_bias32", mx.array(b))
            self.bias_dirty = False


class Offload:
    """budget_gib: memory of the expert slots, a whole number of GiB with a plan (4 to 10; models with
    EXPERT_OFFLOAD: any size). On top come two prompt buffers: POOL_ROUND + 1 experts each with
    prompt_mode pool, all experts of a layer each with scratch. The slots are split over the layers by
    adapter.TURBO_CACHE_PLANS (cache_split "plan"; "even": the same number per layer; models with EXPERT_OFFLOAD: even
    for a size without a plan). self.cache_split: the split in use."""

    defer_slot_write_fence = False

    def __init__(self, model, pkg, budget_gib, fill=True, threads=8, prompt_mode="pool", prefetch=POOL_PREFETCH,
                 cache_split="plan", *, ad, plain_decode=False):
        G = type(model).__init__.__globals__
        self.G = G
        self.ad = adapter = ad
        self.plain_decode = (
            plain_decode and getattr(mx, "__version__", None) == "0.32.4"
            and mx.default_device() == mx.gpu
            and G.get("_exact_enabled", lambda: False)()
        )
        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"unknown prompt mode {prompt_mode!r}: {', '.join(PROMPT_MODES)}")
        if prompt_mode == "pool" and any(n not in G for n in POOL_PACKAGE_NAMES):
            raise ValueError("prompt mode pool does not support this model package revision: use the tested revision")
        self.prompt_mode = prompt_mode
        missing = [n for n in adapter.PACKAGE_NAMES if n not in G]
        if missing:
            raise ValueError(f"unsupported model package (no {', '.join(missing)}): use the tested revision")
        if cache_split not in CACHE_SPLITS:
            raise ValueError(f"unknown cache_split {cache_split!r}: {', '.join(CACHE_SPLITS)}")
        moe = adapter.moe_layers(model)  # [(layer index, switch module, router)]
        self.store = PackageStore(pkg, adapter, threads=threads)
        if [m[0] for m in moe] != self.store.layers:
            self.store.close()
            raise ValueError(f"the model files hold MoE layers {self.store.layers}, the model has {[m[0] for m in moe]}")
        any_size = getattr(adapter, "EXPERT_OFFLOAD", False) or not adapter.TURBO_CACHE_PLANS
        if any_size:  # any size from top_k slots per layer up to all experts
            lo, hi = self.cache_range = cache_range(self.store, adapter.top_k(moe[0][2]))
            if not lo <= budget_gib <= hi:
                self.store.close()
                raise ValueError(f"expert cache must be {lo:.4g} to {hi:.4g} GiB for this model (all experts: "
                                 f"{hi:.4g}), got {budget_gib}")
        self.fill = fill
        # prompts (scratch mode): the cache takes the experts of this many last rows of each prompt call as decode
        # tokens would (see the module docstring); 0: only free slots are filled
        self.prompt_admit = getattr(adapter, "PROMPT_ADMIT_ROWS", 0)
        n_exp = self.store.n_experts
        beta = self.beta = (turbo_beta(budget_gib, self.store) if getattr(adapter, "TURBO_BETA", None) is None
                            else adapter.TURBO_BETA)
        try:
            caps = self.caps = layer_caps(budget_gib, len(moe), n_exp, self.store.record_bytes, adapter.TURBO_CACHE_PLANS,
                                          even=cache_split == "even", any_size=any_size,
                                          plan_for=getattr(adapter, "TURBO_CACHE_PLANS_FOR", None))
        except ValueError:
            self.store.close()
            raise
        # the split in use: plan, or even (asked for, or no plan for this size and model)
        self.cache_split = "plan" if cache_split == "plan" and (not any_size or caps != layer_caps(
            budget_gib, len(moe), n_exp, self.store.record_bytes, {}, any_size=True)) else "even"
        if prompt_mode == "pool" and not supports_pool(moe[0][1]):
            self.store.close()
            raise ValueError("prompt mode pool needs NVFP4 experts (group 16): use --prompt-mode scratch")
        self.caches, self.order = {}, [m[0] for m in moe]
        adapter.prompt_attention_blockwise(model)  # long prompts: no all-at-once attention in the last layer
        for (i, sw, gate), cap in zip(moe, caps):
            c = LayerCache(self, i, cap, self.store, sw, gate, beta)
            sw._off = c
            self.caches[i] = c
        self.next = {a: self.caches[b] for a, b in zip(self.order, self.order[1:])}
        pool = next(iter(self.caches.values())).pool
        rows = POOL_ROUND + 1 if prompt_mode == "pool" else n_exp
        self.scratch = [{k: mx.zeros((rows, *v.shape[1:]), v.dtype) for k, v in pool.items()} for _ in range(2)]
        # the cache slots replace the experts' weights before anything is evaluated: the model was loaded lazily, so
        # the routed experts (14.5 GB) are never read into memory
        for c in self.caches.values():
            c.refresh()
        mx.eval(model.parameters(), *[a for s in self.scratch for a in s.values()])
        self.scratch_np = [numpy_views(s, self.store.keys) for s in self.scratch]
        # pool read-ahead: two buffers of `prefetch` experts; while a layer computes, the next layer's likely uncached
        # experts (guessed from this layer's input with the next router, most used first) are read into one of them
        self.prefetch = prefetch if prompt_mode == "pool" else 0
        self.pf = [{k: mx.zeros((self.prefetch, *v.shape[1:]), v.dtype) for k, v in pool.items()}
                   for _ in range(2 if self.prefetch else 0)]
        mx.eval(*[a for s in self.pf for a in s.values()])
        self.pf_np = [numpy_views(s, self.store.keys) for s in self.pf]
        self.pf_ahead = {}  # layer -> (experts in buffer order, futures, buffer index)
        self.pf_exec = ThreadPoolExecutor(4) if self.prefetch else None
        self.stash, self.ahead, self.router32 = {}, {}, {}
        self.stash_all = None  # turbo: this token's ids of all layers in one array (started at the last MoE layer)
        self._verify_slot_reads = None
        self._batch_decode = False
        self._completed_routes = None
        self.retired_slot_reads = None
        self.enable_retired_slot_reads = False
        self.plain_shared_gate = None
        self.plain_pipeline = False  # engine: token t+1 is built before token t is read (see Engine._tokens)
        self.hold_reads = False  # drop_token: the next boundary leaves the started reads in flight
        self.verifying = False  # engine: a speculative verify call (affine families: its rows take the decode path)
        self.copier = ThreadPoolExecutor(COPY_THREADS) if prompt_mode == "scratch" else None
        if hasattr(adapter, "patch_offload"):
            adapter.patch_offload(self, model)  # the family patches its own MoE calls (decode_layer, prompt_layer)
        else:
            self._patch(G)
        if self.plain_decode:
            from adapters.plain_metal import install
            if install(model, G):
                from adapters.verify_combined_expert_gate import CombinedSingleExpertGate
                self.plain_shared_gate = CombinedSingleExpertGate(G)

    def decode_batch(self, model, inputs, cache):
        """Run one decode step for equal-position requests sharing this expert cache. One row (the last live row of a
        shrunk batch) takes the same MoE path as a single-request decode token."""
        if inputs.ndim != 2 or inputs.shape[0] < 1 or inputs.shape[1] != 1:
            raise ValueError("decode_batch expects single-token rows")
        self._batch_decode = True
        try:
            return model(inputs, cache=cache)
        finally:
            self._batch_decode = False

    def _patch(self, G):
        """Patch the package's MoE classes; each patched call finds its Offload through the layer's cache."""
        adapter = self.ad
        from adapters.verify_expert_reduce import reduce_experts, reduce_single_token

        wide_metal_router = mx.default_device() == mx.gpu and getattr(mx, "__version__", None) == "0.32.4"

        MSG, MoE = adapter.patch_classes(G)
        if not hasattr(MSG, "_orig_sorted_down"):
            MSG._orig_sorted_down = MSG.sorted_down
            MoE._orig_parts = MoE.parts
            MoE._orig_forward = getattr(MoE, "_forward", None)

        def sorted_down(sw, x, indices):
            c = getattr(sw, "_off", None)
            if c is None or getattr(sw, "_bypass", False):
                return MSG._orig_sorted_down(sw, x, indices)
            return c.owner._prompt_layer(sw, c, x, indices)

        def cached(moe, c, x, indices, weights, slots=None, *, with_shared=False):
            """Decode token (or draft verification rows): map the routed experts to cache slots, misses dropped."""
            sw, off = moe.switch_mlp, c.owner
            off.stash[c.layer] = indices
            if c.layer == off.order[-1]:
                # all layers' ids of this token in one array, started now: the boundary reads it with one copy
                off.stash_all = mx.concatenate([v.reshape(-1) for v in off.stash.values()])
                mx.async_eval(off.stash_all)
            if slots is None:
                slots, weights = _turbo_map(c.table_mx, indices, weights, c.dummy_mx)
            if off.plain_decode:
                if with_shared and off.plain_shared_gate is not None:
                    combined = off.plain_shared_gate.project(moe, x, slots, weights)
                    if combined is not None:
                        return combined
                reduced = reduce_single_token(G, sw, x, slots, weights)
                if reduced is not None:
                    return (*reduced, moe.shared_experts(x)) if with_shared else reduced
            if wide_metal_router and x.shape[0] == 1 and 9 <= x.shape[1] <= 16 and verifying():
                if with_shared and moe.shared_experts is not None:
                    gate = getattr(off, "_wide_combined_gate", None)
                    if gate is None:
                        from adapters.verify_combined_expert_gate import CombinedExpertGate

                        gate = off._wide_combined_gate = CombinedExpertGate(G)
                    activation = gate.project(moe, x, slots, sw.gate_up.global_scale)
                    if activation is not None:
                        from adapters.verify_expert_major_down import project_down

                        routed, shared, plan = activation
                        down = sw.down_proj
                        values = project_down(G["_QMV_HEADER"], routed, down["weight"], down["scales"],
                                              down.global_scale, plan, None, packed_plan=True)
                        values = values.reshape(*weights.shape, down["weight"].shape[1])
                        return values, weights, gate.shared_down(moe, shared, x.shape[1])
                projected = reduce_experts(
                    G, sw, x, slots, weights, fuse_activation=True, indexed_input=True,
                    split_projection=True, defer_sum=True,
                )
                if projected is not None and projected[1] is weights:
                    out = projected[0]
                    return (out, weights, moe.shared_experts(x)) if with_shared else (out, weights)
            object.__setattr__(sw, "_bypass", True)
            try:
                out = sw(x, slots)
            finally:
                object.__setattr__(sw, "_bypass", False)
            return (out, weights, moe.shared_experts(x)) if with_shared else (out, weights)

        def route_bonus(g, xr):
            """The router on one row, with the cache bonus (_bias32) in place of the plain correction bias."""
            return adapter.route_with_bias(G, g, xr, getattr(g, "_bias32", None))

        def route_rows(cache, gate, x):
            """Route verification rows with the same scores and cache bonus as decode."""
            if wide_metal_router and x.shape[0] == 1 and 9 <= x.shape[1] <= 16 and G["_exact_enabled"]():
                routed = adapter.route_verify_cached(G, gate, x, getattr(gate, "_bias32", None),
                                                     cache.table_mx, cache.dummy_mx)
                if routed is not None:
                    indices, slots, weights = routed
                    return indices, weights, slots
            xs = x.reshape(-1, 1, x.shape[-1])
            rs = [route_bonus(gate, xs[i:i + 1]) for i in range(xs.shape[0])]
            indices = mx.concatenate([r[0].reshape(1, -1) for r in rs], 0).reshape(*x.shape[:-1], -1)
            weights = mx.concatenate([r[1].reshape(1, -1) for r in rs], 0).reshape(*x.shape[:-1], -1)
            return indices, weights, None

        def verifying():
            return adapter.verifying(G)

        def parts(moe, x, x32):
            c = getattr(moe.switch_mlp, "_off", None)
            if c is None:
                return MoE._orig_parts(moe, x, x32)
            if c.layer == c.owner.order[0]:
                c.owner.start_token(x, x32)
            rows = x32.size // x32.shape[-1]
            slots = None
            if rows > 1 and verifying():
                # draft verification rows: the model's multi-row router would not see the cache bonus
                indices, weights, slots = route_rows(c, moe.gate, x32)
            else:
                routed = None
                if rows == 1 and c.owner.plain_decode and G["_exact_enabled"]():
                    gate = moe.gate
                    routed = adapter.route_verify_cached(G, gate, x32, getattr(gate, "_bias32", None),
                                                         c.table_mx, c.dummy_mx)
                if routed is None:
                    indices, weights = moe.gate.route_f32(x32)
                else:
                    indices, slots, weights = routed
            out, weights, shared = cached(moe, c, x, indices, weights, slots, with_shared=True)
            # decode and draft verification: the GPU starts this layer while Python builds the next
            if rows == 1 or c.owner._batch_decode or verifying():
                mx.async_eval(out, weights, shared)
            return out, weights, shared

        def forward(moe, x):
            """Unfused decode token (a layer with reasoning effort steering skips the fused path): the same routing
            as Router.__call__ but with the cache bonus, then the cache slots, then the model's combine. In turbo,
            draft verification rows take this path too (otherwise they would go through the exact prompt path)."""
            c = getattr(moe.switch_mlp, "_off", None)
            rows = x.size // x.shape[-1]
            if c is None or (rows != 1 and not c.owner._batch_decode and not verifying()):
                return MoE._orig_forward(moe, x)  # prompts: exact experts through sorted_down
            if c.layer == c.owner.order[0]:
                c.owner.start_token(x)
            if rows == 1:
                indices, weights = route_bonus(moe.gate, x)
                slots = None
            else:
                indices, weights, slots = route_rows(c, moe.gate, x)
            if wide_metal_router and x.shape[0] == 1 and 9 <= rows <= 16 and moe.shared_experts is not None:
                out, weights, shared = cached(moe, c, x, indices, weights, slots, with_shared=True)
                mx.async_eval(out, weights, shared)
                return G["_moe_combine"](out, weights, shared)
            out, weights = cached(moe, c, x, indices, weights, slots)
            if rows == 1 or verifying():
                mx.async_eval(out, weights)  # as in parts()
            if moe.shared_experts is not None:
                return G["_moe_combine"](out, weights, moe.shared_experts(x))
            return G["_moe_sum"](out, weights, x)

        MSG.sorted_down = sorted_down
        MoE.parts = parts
        if MoE._orig_forward is not None:
            MoE._forward = forward

    def record_verify_slot_reads(self, output):
        """Record an output that depends on all readers of the current routes."""
        self._verify_slot_reads = self.stash_all, output

    def drop_token(self):
        """The engine undid the decode token just built (its reads are done): forget its routes, it is not
        accounted. Its boundary already accounted the token before it, one boundary early, so the next boundary does
        not publish the reads that started: without the undone token they would still be in flight there."""
        self.stash, self.stash_all = {}, None
        self._verify_slot_reads = self._completed_routes = None
        self.hold_reads = True

    def keep_rows(self, n):
        """Speculative decoding (affine families): only the first n rows of the verify call just made stay in the
        model's caches, so the next boundary accounts only their experts."""
        self.stash = {layer: r[:, :n] for layer, r in self.stash.items()}
        self.stash_all = None

    def complete_plain_token(self):
        """Record that the sampled token has materialized its expert reads."""
        self._completed_routes = self.stash_all

    def start_token(self, *inputs):
        completed = self._completed_routes is not None and self._completed_routes is self.stash_all
        reads = self._verify_slot_reads
        fallback = (self.plain_decode or self.plain_pipeline) and reads is not None and reads[0] is self.stash_all
        if completed or fallback:
            # The first MoE's inputs only use this token's dense layers and attention.
            mx.async_eval(*inputs)
        self.boundary()

    def collect_boundary_routes(self):
        """Collect completed routes and return the fence for writing cache slots."""
        completion, self._verify_slot_reads = self._verify_slot_reads, None
        completed_routes, self._completed_routes = self._completed_routes, None
        early = self.retired_slot_reads
        if early is not None and early.scheduled:
            assert not early.boundary and early.scheduled.keys() <= self.stash.keys()
            early.boundary, early.scheduled = early.scheduled, {}
            if len(early.boundary) == len(self.stash):
                self.stash, self.stash_all = {}, None
                return {}, None
        if not self.stash:
            return {}, None

        route_bundle = self.stash_all

        def wait_slot_readers():
            if completion is not None and completion[0] is route_bundle:
                mx.eval(completion[1])
            else:
                mx.synchronize()

        before_slot_write = None
        if completed_routes is not None and completed_routes is route_bundle:
            pass  # The sampled token already materialized the reads.
        elif self.defer_slot_write_fence:
            fenced = False

            def before_slot_write():
                nonlocal fenced
                if not fenced:
                    wait_slot_readers()
                    fenced = True
        else:
            wait_slot_readers()

        if route_bundle is not None and len(self.stash) == len(self.order):
            flat = np.array(route_bundle).tolist()
            ids = {}
            offset = 0
            for layer, routes in self.stash.items():
                ids[layer] = flat[offset:offset + routes.size]
                offset += routes.size
        else:
            ids = {layer: np.array(routes).reshape(-1).tolist() for layer, routes in self.stash.items()}
        if early is not None:
            # A failed verification may have submitted only part of the round.
            for layer in early.boundary:
                ids.pop(layer, None)
        self.stash, self.stash_all = {}, None
        return ids, before_slot_write

    def update_layer_cache(self, layer, routes, before_slot_write):
        """Publish and refresh one layer immediately before its verification."""
        cache = self.caches[layer]
        early = self.retired_slot_reads
        if early is not None and early.consume(layer):
            cache.refresh()
            return
        cache.publish()
        if routes is not None:
            cache.account(routes, before_slot_write)
        cache.refresh()

    def boundary(self):
        """Publish completed reads, account routes and refresh for the next token."""
        ids, before_slot_write = self.collect_boundary_routes()
        early = self.retired_slot_reads
        hold, self.hold_reads = self.hold_reads, False  # see drop_token
        for layer, cache in self.caches.items():
            if not hold and (early is None or not early.consume(layer)):
                cache.publish()
        for layer, routes in ids.items():
            self.caches[layer].account(routes, before_slot_write)
        for cache in self.caches.values():
            cache.refresh()

    def finish(self):
        """After a decode loop: account the last token so the cache state carries over."""
        self.boundary()

    def decode_layer(self, c, sw, x, indices, weights):
        """Adapter hook (affine families): one decode token of one MoE layer on the cache slots. Uncached experts
        map to the zero slot and their weight is dropped, the kept weights scaled back to the original sum. Returns
        (the switch module's expert outputs, weights in the router's dtype)."""
        self.stash[c.layer] = indices
        if c.layer == self.order[-1]:
            # all layers' ids of this token in one array, started now: the boundary reads it with one copy
            self.stash_all = mx.concatenate([v.reshape(-1) for v in self.stash.values()])
            mx.async_eval(self.stash_all)
        slots, w = _turbo_map(c.table_mx, indices, weights, c.dummy_mx)
        y = sw(x, slots)
        if self.plain_pipeline and c.layer == self.order[-1]:
            self.record_verify_slot_reads(y)  # the slot-write fence waits on this token's last MoE, not its sample
        return y, w.astype(weights.dtype)

    def prompt_layer(self, c, sw, x, indices, guess_x=None):
        """Adapter hook (affine families): a multi-token call of one MoE layer, the model's switch module on a
        scratch buffer that holds the experts the prompt uses. guess_x: the input the next layer's router guesses its
        experts from (default x)."""
        return self._prompt_layer(sw, c, x, indices, compute=lambda: sw(x, indices), guess_x=guess_x)

    def _prompt_layer(self, sw, c, x, indices, compute=None, guess_x=None):
        """A multi-token call of one MoE layer, computed on the scratch buffers (see the module docstring)."""
        j = self.order.index(c.layer)
        if j == 0:
            self.boundary()  # account the last decoded token
            for cc in self.caches.values():  # and wait for every read, so the slots are settled here
                cc.publish()
                cc.refresh()
            self._drop_ahead()
        c.gs_dirty = True  # the layer gets the scratch weights and scales below; refresh() puts the slots back
        try:
            if self.prompt_mode == "pool":
                return self._prompt_layer_pool(sw, c, x, indices)
            return self._prompt_layer_scratch(sw, c, x, indices, j, compute, guess_x)
        except BaseException:
            self._drop_ahead()
            raise
        finally:
            c.refresh()

    def _drop_ahead(self):
        """Forget the read-ahead, after its reads are done (they write into the scratch / read-ahead buffers)."""
        for _, futs in self.ahead.values():
            wait(futs)
        self.ahead = {}
        for _, futs, _ in self.pf_ahead.values():
            wait(futs)
        self.pf_ahead = {}

    def _guess(self, nxt, x, k=None):
        """The next MoE layer's likely experts from input x (its router weight in float32 is kept per layer)."""
        w = self.router32.get(nxt.layer)
        if w is None:
            w = self.router32[nxt.layer] = self.ad.router_weight32(nxt.gate)
        return self.ad.guess_experts(nxt.gate, w, x, k)

    def _prompt_layer_scratch(self, sw, c, x, indices, j, compute=None, guess_x=None):
        mx.eval(indices)
        idx = np.array(indices).reshape(-1)
        cnt = np.bincount(idx, minlength=self.store.n_experts)
        used = [int(e) for e in np.nonzero(cnt)[0]]
        buf, buf_np = self.scratch[j % 2], self.scratch_np[j % 2]
        have, ahead_futs = self.ahead.pop(c.layer, (set(), []))
        jobs, copies = [], []
        for e in used:
            if e in have:
                continue
            if e in c.slot:
                copies.append((e, c.slot[e]))
            else:
                jobs.append((e, byte_views(buf_np, e)))
        futs = ahead_futs + self.store.submit(c.layer, jobs)  # queued before the read-ahead below
        # disk reads first, then the cached experts' copies on other threads, so both run at the same time
        futs += [self.copier.submit(_copy_rows, buf_np, c.np, part) for part in _chunks(copies, COPY_THREADS)]
        nxt = self.next.get(c.layer)
        if nxt is not None:
            guess = self._guess(nxt, x if guess_x is None else guess_x, SCRATCH_GUESS_K)
            gset = np.nonzero(np.bincount(np.array(guess).reshape(-1), minlength=self.store.n_experts))[0]
            other = self.scratch_np[(j + 1) % 2]
            gjobs = [(int(e), byte_views(other, int(e))) for e in gset if int(e) not in nxt.slot]
            self.ahead[nxt.layer] = ({e for e, _ in gjobs}, self.store.submit(nxt.layer, gjobs))
        wait(futs)
        for f in futs:
            f.result()
        c.access += len(idx)
        c.hits += int(sum(cnt[e] for e in used if e in c.slot))
        if self.store.gs_gate_up is not None:
            self.ad.install_experts(sw, buf, mx.array(self.store.gs_gate_up[c.layer]),
                                    mx.array(self.store.gs_down[c.layer]))
        else:
            self.ad.install_experts(sw, buf)
        out = type(sw)._orig_sorted_down(sw, x, indices) if compute is None else compute()
        mx.eval(out)
        if self.fill and c.free:
            c.fill_free(cnt, buf_np)
        if self.prompt_admit:
            c.admit(_recent(idx[-self.prompt_admit * indices.shape[-1]:]), buf_np, self.copier)
        c.gs_dirty = True
        return out

    def _prompt_layer_pool(self, sw, c, x, indices):
        """prompt_mode pool: the same per-(token, k) expert outputs as the scratch path without all-expert buffers.
        Pass A computes the pairs whose expert is cached on the cache slots; then the uncached experts come from disk
        POOL_ROUND at a time into a small buffer and their pairs are computed and written into place. Every sub-batch runs
        the expert kernel the scratch path picks for the whole prompt, so the outputs have the scratch path's bits.
        Returned in natural row order with an identity inverse order, so the caller's combine is unchanged."""
        mx.eval(indices)
        K, D = indices.shape[-1], x.shape[-1]
        xf = x.reshape(-1, D)
        idx = np.array(indices).reshape(-1, K)
        T = idx.shape[0]
        n_exp = self.store.n_experts
        cnt = np.bincount(idx.reshape(-1), minlength=n_exp)
        used = [int(e) for e in np.nonzero(cnt)[0]]
        c.access += idx.size
        c.hits += int(sum(cnt[e] for e in used if e in c.slot))
        # pass A: the pairs whose expert is in the cache, on the cache slots
        c.install()
        c.gs_dirty = True  # the rounds below install their own global scales; refresh() restores the slots' ones
        tb = c.table[idx]
        # every sub-batch uses the expert kernel the scratch path picks for the whole prompt (pairs vs all experts),
        # so the per-pair outputs have the scratch path's bits (see pool_kernels.expert_pairs)
        cls = kernel_class(self.G, T * K, n_exp)
        flat_tb = tb.reshape(-1)
        hp = np.nonzero(flat_tb != c.dummy)[0]
        out = mx.zeros((T * K, D), xf.dtype)
        if hp.size:  # never with zero rows: the model's expert kernels do not build for empty inputs
            out[mx.array(hp.astype(np.uint32))] = expert_pairs(  # a scatter write, no arithmetic
                self.G, sw, xf[mx.array((hp // K).astype(np.uint32))], c.pool,
                (mx.array(c.gs["gu"]), mx.array(c.gs["dn"])), flat_tb[hp], cls, n_exp)
            mx.eval(out)
        pf_list, pf_futs, pf_b = self.pf_ahead.pop(c.layer, ([], [], 0))
        submitted = list(pf_futs)  # waited for before this layer returns (the buffer is reused two layers on)
        pf_have = {e: i for i, e in enumerate(pf_list)}
        missing = [e for e in used if e not in c.slot]
        pre = [e for e in missing if e in pf_have]  # read ahead while the previous layer computed
        fill = []
        if self.fill and c.free:  # cold start: the prompt's most used experts go into the free slots (as fill_free)
            order = [int(e) for e in np.argsort(-cnt, kind="stable") if cnt[e] > 0 and int(e) not in c.slot]
            fill = order[: len(c.free)]
        fill_slot = {e: c.free.pop() for e in fill}
        try:
            rest = [e for e in missing if e not in pf_have]
            rounds = [rest[i:i + POOL_ROUND] for i in range(0, len(rest), POOL_ROUND)]
            gs_gu, gs_dn = self.store.gs_gate_up[c.layer], self.store.gs_down[c.layer]
            gu, dn = sw.gate_up, sw.down_proj

            def submit(r):
                buf_np = self.scratch_np[r % 2]
                fs = self.store.submit(c.layer, [(e, byte_views(buf_np, i)) for i, e in enumerate(rounds[r])])
                submitted.extend(fs)
                return fs

            futs = submit(0) if rounds else []
            self._read_ahead_pool(c, x)  # the next layer's likely experts, behind this layer's first round
            if pre:  # this layer's read-ahead experts: one more sub-batch on the read-ahead buffer
                wait(pf_futs)
                for f in pf_futs:
                    f.result()
                pbuf, pbuf_np = self.pf[pf_b], self.pf_np[pf_b]
                g = np.zeros(self.prefetch, np.float32), np.zeros(self.prefetch, np.float32)
                g[0][: len(pf_list)] = gs_gu[pf_list]
                g[1][: len(pf_list)] = gs_dn[pf_list]
                mp = np.nonzero(np.isin(idx.reshape(-1), pre))[0]
                pos = np.zeros(n_exp, np.int64)
                pos[pf_list] = np.arange(len(pf_list))
                out[mx.array(mp.astype(np.uint32))] = expert_pairs(
                    self.G, sw, xf[mx.array((mp // K).astype(np.uint32))], pbuf,
                    (mx.array(g[0]), mx.array(g[1])), pos[idx.reshape(-1)[mp]], cls, n_exp)
                mx.eval(out)
                for e in pre:
                    if e in fill_slot:
                        for k in c.np:
                            c.np[k][fill_slot[e]] = pbuf_np[k][pf_have[e]]
            for r, E in enumerate(rounds):
                buf, buf_np = self.scratch[r % 2], self.scratch_np[r % 2]
                pos = np.full(n_exp, POOL_ROUND, np.int64)  # expert -> row of this buffer, POOL_ROUND = zero row
                pos[E] = np.arange(len(E))
                g = np.zeros(POOL_ROUND + 1, np.float32), np.zeros(POOL_ROUND + 1, np.float32)
                g[0][: len(E)] = gs_gu[E]
                g[1][: len(E)] = gs_dn[E]
                mp = np.nonzero(np.isin(idx.reshape(-1), E))[0]
                nxt = submit(r + 1) if r + 1 < len(rounds) else []  # into the other buffer, free since its eval
                wait(futs)
                for f in futs:
                    f.result()
                out[mx.array(mp.astype(np.uint32))] = expert_pairs(
                    self.G, sw, xf[mx.array((mp // K).astype(np.uint32))], buf,
                    (mx.array(g[0]), mx.array(g[1])), pos[idx.reshape(-1)[mp]], cls, n_exp)
                mx.eval(out)
                for i, e in enumerate(E):
                    if e in fill_slot:
                        for k in c.np:
                            c.np[k][fill_slot[e]] = buf_np[k][i]
                futs = nxt
        except BaseException:
            wait(submitted)  # the reads write into the small buffers
            c.free.extend(reversed(list(fill_slot.values())))  # the slots were not filled
            raise
        wait(pf_futs)  # unused read-ahead too: its buffer takes the read-ahead of the layer after next
        for e in fill:
            c._place(e, fill_slot[e])
        return out.reshape(T * K, 1, D), mx.arange(T * K, dtype=mx.uint32)  # as the sorted path: [pairs, 1, D]

    def _read_ahead_pool(self, c, x):
        """Pool read-ahead: the next MoE layer's likely uncached experts into the free read-ahead buffer."""
        nxt = self.next.get(c.layer)
        if not self.prefetch or nxt is None:
            return
        cnt = np.bincount(np.array(self._guess(nxt, x)).reshape(-1), minlength=self.store.n_experts)
        order = [int(e) for e in np.argsort(-cnt, kind="stable") if cnt[e] > 0 and int(e) not in nxt.slot]
        E = order[: self.prefetch]
        b = (self.order.index(nxt.layer)) % 2
        buf_np = self.pf_np[b]
        self.store.n_read += len(E)
        futs = [self.pf_exec.submit(self.store.read_expert, nxt.layer, e, byte_views(buf_np, i)) for i, e in enumerate(E)]
        self.pf_ahead[nxt.layer] = (E, futs, b)

    def stats(self):
        cs = self.caches.values()
        h, a = sum(c.hits for c in cs), sum(c.access for c in cs)
        return dict(hits=h, access=a, hit_rate=h / max(a, 1), dropped=sum(c.dropped for c in cs),
                    n_read=self.store.n_read)

    def reset_stats(self):
        for c in self.caches.values():
            c.hits = c.access = c.dropped = 0
        self.store.n_read = 0

    def close(self):
        """Wait for pending reads and close the model files (the model is unusable afterwards)."""
        if self.retired_slot_reads is not None:
            self.retired_slot_reads.close()
        self._drop_ahead()
        for c in self.caches.values():
            wait(c.futs)
        for ex in (self.pf_exec, self.copier):
            if ex is not None:
                ex.shutdown(wait=True)
        self.store.close()
