"""What this project knows about one model: Raon-1 mini, MLX package KRAFTON/Raon-1-mini-mlx (NVFP4 experts with a
per-expert global scale, gate_up merged, a router with a selection-only correction bias).

The rest of the code (expert reads, cache, offload policy, generation) reaches the model through these names. Supporting
another MoE model means a module like this one: where its experts are, how one expert is packed into a record and
installed into cache slots, how its router selects with a bias, which classes to patch, and its optional features."""
import numpy as np
import mlx.core as mx

# ---- package and download ------------------------------------------------------------------------------------------
NAME = "Raon-1 mini"
MODEL_ID = "raon-1-mini"
MODEL_TYPES = ("raon1_mini",)
OFFLOAD = True  # routed experts on disk with a cache in memory (offload.py)
SIZE_GB = 18.7
REPO = "KRAFTON/Raon-1-mini-mlx"
REVISION = "f4b4a36ab4e72fa29fdad69e08bd27309bf52fcf"  # tested revision
PATTERNS = ["*.json", "*.jinja", "*.py", "tokenizer*", "model-*.safetensors", "head_*.safetensors", "dflash2/*", "NOTICE",
            "README.md"]
HEAD_STAGE1 = "head_stage1_a2g64gm.safetensors"  # two-stage output head: 2-bit first stage shipped with the model
DRAFT_DIR = "dflash2"                            # DFlash2 draft model shipped with the model
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
# expert cache slots per MoE layer (positions 0..23) for each cache size in GiB: more slots where the routing weight
# of the experts a token would miss is larger, made from the routing of other prompts (see README)
TURBO_CACHE_PLANS = {
    4: (48, 64, 64, 72, 44, 40, 40, 32, 36, 24, 32, 40, 32, 32, 33, 40, 32, 24, 28, 28, 28, 28, 32, 40),
    5: (64, 72, 72, 80, 56, 56, 56, 44, 44, 32, 36, 48, 40, 40, 44, 48, 44, 32, 36, 36, 34, 36, 44, 48),
    6: (72, 80, 80, 96, 64, 64, 64, 54, 56, 44, 48, 56, 48, 48, 48, 64, 56, 40, 48, 48, 44, 44, 48, 56),
    7: (80, 96, 96, 96, 72, 72, 72, 56, 64, 48, 56, 64, 64, 64, 56, 72, 64, 48, 56, 56, 56, 56, 64, 71),
    8: (80, 96, 99, 112, 80, 80, 80, 72, 80, 56, 64, 72, 72, 72, 72, 80, 80, 56, 72, 64, 64, 72, 72, 80),
    9: (96, 96, 112, 112, 96, 96, 96, 80, 96, 64, 80, 88, 80, 80, 80, 96, 80, 72, 80, 72, 64, 80, 80, 80),
    10: (112, 112, 112, 112, 96, 96, 96, 96, 96, 80, 96, 96, 80, 92, 96, 96, 96, 80, 96, 80, 80, 96, 96, 96),
}
END_OF_TURN = "<|im_end|>\n"  # what the chat template puts after an assistant answer


def end_of_turn(tok):
    return END_OF_TURN


def raw_prefix(tok):
    return ""  # raw completions are sent as given


def load(pkg, lazy=True):
    from mlx_lm import load as mlx_load
    return mlx_load(pkg, trust_remote_code=True, lazy=lazy)

# ---- expert tensors and the record of one expert --------------------------------------------------------------------
# a record = gate_up codes (up rows first, then gate) | gate_up scales | down codes | down scales
PARTS = [("up_proj", "weight"), ("gate_proj", "weight"), ("up_proj", "scales"), ("gate_proj", "scales"),
         ("down_proj", "weight"), ("down_proj", "scales")]
DTYPES = {"U32": np.uint32, "U8": np.uint8}
SLOT_KEYS = ("gu_w", "gu_s", "dn_w", "dn_s")  # gate_up codes, gate_up scales, down codes, down scales
# (projection, kind) -> (slot array index, half): up rows first, then gate
SLOT_PIECES = {("up_proj", "weight"): (0, 0), ("gate_proj", "weight"): (0, 1), ("up_proj", "scales"): (1, 0),
               ("gate_proj", "scales"): (1, 1), ("down_proj", "weight"): (2, 0), ("down_proj", "scales"): (3, 0)}


def is_expert_tensor(name):
    return ".moe.switch_mlp." in name


def expert_tensor_id(name):
    """(MoE layer, projection, kind) of an expert tensor name, None for other tensors."""
    if not is_expert_tensor(name):
        return None
    p = name.split(".")
    return int(p[2]), p[-2], p[-1]


def record_layout(loc):
    """MoE layers, expert count, record bytes and the four slot arrays [(key, shape, dtype)] of one expert, from
    locate()'s {(layer, proj, name): (file, offset, bytes per expert, shape, dtype, n_experts)}."""
    layers = sorted({k[0] for k in loc})
    if not layers:
        raise ValueError("no MoE expert tensors found")
    for l in layers:
        for proj, name in PARTS:
            if (l, proj, name) not in loc:
                raise ValueError(f"layer {l}: missing {proj}.{name}")
    n_experts = {loc[(l, p, m)][5] for l in layers for p, m in PARTS}
    if len(n_experts) != 1:
        raise ValueError(f"expert counts differ between tensors: {sorted(n_experts)}")
    l0 = layers[0]
    shape = lambda p, m: loc[(l0, p, m)][3]
    dt = lambda p, m: loc[(l0, p, m)][4]
    for p, m in (("up_proj", "weight"), ("up_proj", "scales")):
        if shape(p, m) != shape("gate_proj", m):
            raise ValueError(f"up and gate {m} shapes differ: unsupported model package")
    parts = [("gu_w", (2 * shape("up_proj", "weight")[0], *shape("up_proj", "weight")[1:]), dt("up_proj", "weight")),
             ("gu_s", (2 * shape("up_proj", "scales")[0], *shape("up_proj", "scales")[1:]), dt("up_proj", "scales")),
             ("dn_w", shape("down_proj", "weight"), dt("down_proj", "weight")),
             ("dn_s", shape("down_proj", "scales"), dt("down_proj", "scales"))]
    rec = sum(int(np.prod(s)) * np.dtype(d).itemsize for _, s, d in parts)
    return layers, n_experts.pop(), rec, parts


def split_global_scales(gs):
    """{(layer, proj): per-expert global scales} -> ({layer: gate_up scales}, {layer: down scales})."""
    layers = sorted({l for l, _ in gs})
    for l in layers:
        if not np.array_equal(gs[(l, "up_proj")], gs[(l, "gate_proj")]):
            raise ValueError(f"layer {l}: up and gate global scales differ, unsupported model package")
    return {l: gs[(l, "up_proj")] for l in layers}, {l: gs[(l, "down_proj")] for l in layers}


# ---- model structure, cache slots, routing ---------------------------------------------------------------------------
# names of the package (its modeling code) the offload patches use
PACKAGE_NAMES = ("MergedSwitchGLU", "MoE", "cached_array", "_router_scores", "_router_weights", "_moe_combine", "_moe_sum")


def moe_layers(model):
    """[(layer index, switch module, router)] of the MoE layers."""
    return [(i, l.moe.switch_mlp, l.moe.gate) for i, l in enumerate(model.model.layers) if l.is_moe]


def patch_classes(G):
    """The classes whose methods the offload replaces: the experts module and the MoE block."""
    return G["MergedSwitchGLU"], G["MoE"]


def slot_arrays(sw, n):
    """Zeroed arrays of n expert slots shaped like the switch module's expert tensors (NVFP4 codes and scales)."""
    gu, dn = sw.gate_up, sw.down_proj
    return dict(gu_w=mx.zeros((n, *gu["weight"].shape[1:]), mx.uint32),
                gu_s=mx.zeros((n, *gu["scales"].shape[1:]), mx.uint8),
                dn_w=mx.zeros((n, *dn["weight"].shape[1:]), mx.uint32),
                dn_s=mx.zeros((n, *dn["scales"].shape[1:]), mx.uint8))


def n_experts_of(sw):
    return sw.gate_up["weight"].shape[0], sw.down_proj["weight"].shape[0]


def install_experts(sw, arrays, gs_gate_up=None, gs_down=None):
    """Point the switch module at expert arrays (cache slots or a prompt buffer) and, if given, their global scales."""
    gu, dn = sw.gate_up, sw.down_proj
    gu["weight"], gu["scales"] = arrays["gu_w"], arrays["gu_s"]
    dn["weight"], dn["scales"] = arrays["dn_w"], arrays["dn_s"]
    if gs_gate_up is not None:
        gu.global_scale, dn.global_scale = gs_gate_up, gs_down


def correction_bias(router):
    """The router's selection-only bias as float32 numpy (the cache bonus is added to it)."""
    return np.array(router.e_score_correction_bias.astype(mx.float32))


def route_with_bias(G, router, x, bias):
    """Router.__call__ on one row with `bias` in place of the correction bias: (expert ids, weights)."""
    w32 = G["cached_array"](router, "_w32", lambda: router.weight.astype(mx.float32))
    scores, ranked = G["_router_scores"](x, w32, router.e_score_correction_bias if bias is None else bias)
    idx = mx.stop_gradient(mx.argsort(-ranked, axis=-1)[..., : router.top_k])
    if router.renormalize:
        wts = G["_router_weights"](scores, idx, G["cached_array"](router, "_scale32", lambda: mx.array(router.scale, mx.float32)))
    else:
        wts = mx.take_along_axis(scores, idx, axis=-1) * router.scale
    return idx, wts


def route_verify_cached(G, router, x, bias, table, dummy):
    if (router.weight.dtype != mx.bfloat16 or router.weight.shape[0] != 128 or router.top_k != 6
            or not router.renormalize or "exact_router_logits" not in G):
        return None
    from adapters.verify_router_topk import top_six_cached

    logits = G["exact_router_logits"](x.astype(mx.float32), router.weight).reshape(*x.shape[:-1], 128)
    activation_header = G.get("_MLX_ACT_HEADER")
    values = logits if activation_header else mx.sigmoid(logits)
    selection_bias = router.e_score_correction_bias if bias is None else bias
    scale = G["cached_array"](router, "_scale32", lambda: mx.array(router.scale, mx.float32))
    return top_six_cached(values, selection_bias.astype(mx.float32), table, dummy, scale,
                          activation_header=activation_header)


def router_weight32(router):
    """The router weight in float32 (for guess_experts)."""
    return router.weight.astype(mx.float32)


def guess_experts(router, w32, x, k=None):
    """Likely experts of the next layer from this layer's input (the prompt read-ahead): the k (default top_k) best
    of the router's selection scores per row. w32 = the router weight in float32."""
    ranked = mx.sigmoid(x.reshape(-1, x.shape[-1]).astype(mx.float32) @ w32.T) + \
        router.e_score_correction_bias.astype(mx.float32)
    k = k or router.top_k
    return mx.argpartition(-ranked, k - 1, axis=-1)[:, :k]


def verifying(G):
    """True inside the draft's verification forward."""
    state = G.get("_STATE")
    return state is not None and getattr(state, "verify", False)


# ---- generation features -----------------------------------------------------------------------------------------------
def eval_cache_per_layer(model):
    """During a prompt, evaluate each layer's cache state right after the layer. Otherwise the linear-attention
    layers' conv state stays a lazy slice of the layer's whole input until the forward ends (8K tokens: ~4.3 GB more
    peak memory). Results are unchanged."""
    cls = type(model.model.layers[0])
    if getattr(cls, "_cache_eval", False):
        return
    orig = cls.__call__

    def call(self, stream, mask=None, cache=None, *args, **kw):  # extra args: e.g. the effort alpha
        out = orig(self, stream, mask, cache, *args, **kw)
        if cache is not None and stream.shape[1] > 8:
            mx.eval(cache.state)
        return out
    cls.__call__ = call
    cls._cache_eval = True


def prompt_attention_blockwise(model):
    """The package leaves the last layer's prompt attention lazy (computed only if its output is used). The offload
    evaluates every MoE layer's output, which forces that attention at once: every query block's rope scores together,
    about 1 GB per 1,024 rows and 32K keys. Evaluated block by block like the other layers instead (same blocks, same
    kernels, so the same bits)."""
    attn = getattr(model.model.layers[-1], "self_attn", None)
    if getattr(attn, "lazy_prompt", False):
        attn.lazy_prompt = False


def package_fn(G, name):
    if name not in G:
        raise ValueError(f"this model package has no {name}: use the tested revision")
    return G[name]


def set_effort(model, cache, effort):
    """Reasoning effort steering of a new KV cache (None: the model's default)."""
    if hasattr(model, "set_reasoning_effort"):
        model.set_reasoning_effort(cache, effort)


def check_effort(model, effort):
    """Reasoning effort: none (thinking off), low, medium, high, xhigh, max, or None for the model's default."""
    if effort is None:
        return
    if effort not in EFFORTS:
        raise ValueError(f"unknown reasoning effort {effort!r}: {', '.join(EFFORTS)}")
    if hasattr(model, "reasoning_effort_alpha"):
        model.reasoning_effort_alpha(effort)  # raises ValueError for other names
    elif effort != "none":
        raise ValueError(f"this model has no reasoning effort steering: {effort!r}")


def greedy(G, logits):
    """The package's greedy pick of one row (exact argmax with its tie rule)."""
    return int(G["_greedy_row"](logits).item())


def next_token(G, logits):
    """greedy() as a pending array: the pipelined decode (RAON_PLAIN_PIPELINE=1) feeds it to the next step."""
    return G["_greedy_row"](logits)


def sampling(G, temperature=0.0, top_p=1.0, *, top_k=0, seed=None):
    return G["SamplingParams"](temperature=temperature, top_p=top_p, top_k=top_k, seed=seed)


def head_request(G, model, sampling_params):
    """Context of one request with the two-stage head (the package picks the head for greedy or sampling)."""
    return G["_head_request"](model, sampling_params)


def enable_two_stage_head(G, model, pkg):
    """Output head in two stages: a 2-bit first stage shipped with the model picks candidates, the exact head scores them."""
    from pathlib import Path
    package_fn(G, "enable_two_stage_head")(model, True, Path(pkg) / HEAD_STAGE1)


def draft_generator(G, model, pkg, offload=True, prompt_cache_gb=None, offloader=None, *,
                    disk_embedding=False, greedy_projection=None, partitioned_head=None):
    """Speculative decoding with the model's DFlash2 draft. prompt_cache_gb caps the freed buffers MLX keeps while a
    prompt is processed (the package allows 4 GB)."""
    from pathlib import Path
    if prompt_cache_gb is not None and "_PREFILL_CACHE_LIMIT" in G:
        G["_PREFILL_CACHE_LIMIT"] = int(prompt_cache_gb * 1e9)
    gen = package_fn(G, "DFlash2Generator")(model, Path(pkg) / DRAFT_DIR)
    # The generator can build the next graph while the GPU runs (same outputs); the offload synchronizes at every
    # token boundary, which turns that into extra work, so it is off with the offload.
    gen.overlap = not offload
    if offloader is not None:
        from adapters.verify_compiled_recurrent import supports_compiled_verifier
        compiled = supports_compiled_verifier(gen, G, offloader)
        if (greedy_projection is not None or partitioned_head is not None) and not compiled:
            raise ValueError("The Metal greedy head requires the compiled DFlash2 verifier")
        if compiled:
            from adapters.draft_convolution import use_fused_draft_convolution
            from adapters.mla_rotary_score import use_single_rotary_mla
            from adapters.draft_prebuild import use_accepted_draft_prebuild
            from adapters.draft_prefill import use_trimmed_draft_prefill
            from adapters.single_rda_fusion import use_fused_single_rda
            from adapters.two_stage_head_selection import use_bf16_two_stage_selection
            from adapters.verify_compiled_recurrent import RecurrentVerifier
            from adapters.verify_mla_batch import use_batched_verify_mla
            from adapters.verify_output_head import use_tiled_mxfp8_verify_head
            from adapters.verify_rda_preparation import use_fused_verify_rda_preparation
            from adapters.verify_rda_tiled import use_tiled_verify_rda
            from adapters.verify_shared_activation import use_shared_projection_epilogue

            use_single_rotary_mla(gen, G)
            use_fused_single_rda(gen, G)
            use_fused_draft_convolution(gen.draft, G, compile_phases=True)
            metal = mx.default_device() == mx.gpu
            if metal and getattr(mx, "__version__", None) == "0.32.4":
                from adapters.draft_attention_epilogue import use_fused_draft_attention_epilogue
                use_fused_draft_attention_epilogue(gen.draft, G)
            use_batched_verify_mla(
                gen, G, fuse_rotary=True, fuse_value=True,
                pair_long_rows=metal and prompt_cache_gb is not None and prompt_cache_gb <= 0.625,
            )
            use_fused_verify_rda_preparation(gen, G, fold_output_scale=True)
            RecurrentVerifier(G, gen, offloader, expert_major_down=True).install(gen, max_rows=24 if metal else 8)
            if partitioned_head is None:
                use_tiled_mxfp8_verify_head(G, model)
            else:
                from adapters.verify_partitioned_head import install_partitioned_head

                greedy_projection = install_partitioned_head(model, G, partitioned_head)
            use_shared_projection_epilogue(gen, G)
            use_tiled_verify_rda(gen, G, packed=True, reuse_delta=metal)
            use_bf16_two_stage_selection(G, model)
            stable_metal = metal and disk_embedding and mx.__version__ == "0.32.4"
            if stable_metal:
                from adapters.draft_selector import use_host_selector
                from adapters.verify_stable_sampling import use_stable_verify_sampling
                use_host_selector(gen.draft)
                use_stable_verify_sampling(gen, G)
            if greedy_projection is not None:
                from adapters.verify_greedy_head import use_greedy_output_head

                use_greedy_output_head(gen, G, greedy_projection, partitioned=partitioned_head is not None)
            use_accepted_draft_prebuild(
                gen, prepare_partial=metal and disk_embedding, greedy_scores_only=stable_metal,
            )
            if disk_embedding:
                use_trimmed_draft_prefill(
                    gen, G, project_context=metal and mx.__version__ == "0.32.4",
                )
                if metal:
                    from adapters.plain_metal import use_fallback_plain_metal
                    use_fallback_plain_metal(gen, G, offloader, partitioned_head=partitioned_head is not None)
            offloader.defer_slot_write_fence = True
    return gen


def draft_verify_counter(gen):
    """Wrap the draft generator's verification so the number of passes can be read (accepted tokens per pass)."""
    count = [0]
    verify = gen._verify

    def counted(*args, **kw):
        count[0] += 1
        return verify(*args, **kw)
    gen._verify = counted
    return count
