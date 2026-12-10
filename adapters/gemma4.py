"""Gemma 4 (MoE 26B-A4B and the dense sizes) with mlx_lm's gemma4 model code. Fully in memory by default; with an
expert cache size (26B-A4B only) the routed experts stay on disk with a cache in memory (offload.py, affine_moe.py).
Text only: mlx_lm drops the vision and audio weights.

Each decoder layer runs a dense MLP next to the MoE. The Router takes the layer's residual stream h (rms_norm with a
learned scale, an 8-bit projection, top-8 of the raw logits, softmax of the eight times per_expert_scale); the experts
take pre_feedforward_layernorm_2(h). The offload patches both modules of every MoE layer: the router adds the cache
bonus to the logits for the selection only and starts the token boundary at the first layer; the experts run on the
cache slots (decode) or a scratch buffer (prompts)."""
import numpy as np
import mlx.core as mx

from adapters.resident import *  # noqa: F401,F403
from adapters.resident import PATTERNS as _PATTERNS
from adapters.affine_moe import *  # noqa: F401,F403
from adapters.affine_moe import linear_weight32, swap_class, tensor_id

NAME = "Gemma 4"
MODEL_TYPES = ("gemma4", "gemma4_text", "gemma4_unified")
REPO = "mlx-community/gemma-4-26b-a4b-it-4bit"
REVISION = "0d77464eeb233a2da68ebf9d7dc4edaac7db956d"  # pinned default revision
SIZE_GB = 15.4
PATTERNS = _PATTERNS + ["processor_config.json"]
# expert cache: bonus added to the router's raw logits of cached experts (selection only). Not yet calibrated against
# quality: 0.1 is about 2x (Gemma 4) and 4x (Qwen4) the median gap between the 8th and 9th logit of a decode token;
# a sweep of 0 to 0.5 on one conversation at 6 and 8 GiB showed no clear quality trend (multi-model-20261209 study)
TURBO_BETA = 0.1
# expert cache slots per MoE layer (positions 0..29) for each cache size in GiB (Gemma 4 26B-A4B only: the plans
# apply when the model has these MoE layers, experts and record bytes; other sizes split evenly): more slots where
# the routing weight of the experts a token would miss is larger, simulated on the routing of 128 prompts that
# are not the evaluation prompts (multi-model-20261209 study, run 20261209-2012-cache-plans). Kept only for the sizes
# where, on 64 held-out prompts, neither top-1 nor KL against the model in memory was worse than the even split
# (6 and 10 GiB: not kept, those sizes split evenly).
TURBO_CACHE_PLANS_FOR = (30, 128, 3345408)  # (MoE layers, experts per layer, record bytes)
TURBO_CACHE_PLANS = {
    4: (64, 72, 52, 48, 36, 44, 44, 48, 44, 40, 28, 32, 32, 32, 32, 40, 40, 36, 44, 40, 40, 40, 36, 40, 40, 40, 48,
        44, 55, 52),
    8: (116, 120, 104, 92, 76, 84, 88, 96, 96, 84, 60, 72, 72, 80, 71, 96, 84, 84, 84, 80, 76, 72, 68, 72, 76, 76, 92,
        92, 104, 100),
}
# speculative decoding (--draft): z-lab's DFlash draft for gemma-4-26B-A4B-it (bf16, 0.86 GB, block 16)
DRAFT_REPO = "z-lab/gemma-4-26B-A4B-it-DFlash"
DRAFT_REVISION = "77d4202772dfe50b2396ec7bac9cfffc7b9e7057"  # pinned default revision
# proposals verified per round: 4 of the draft's 15 (M4 Max, 8 prompts x 128 tokens in memory: 147 tok/s at 4, 114
# at 15, plain 127; a 16-row verify call takes 40 ms, a one-row call 10 ms)
DRAFT_VERIFY = 4
# tokens per round below which the draft pauses (specdec.Speculator): M4 Max, 2026-12-09 exclusive bench (40 prompts x
# 3): a round took 25.4 ms in memory and 24.7 ms with the 8 GiB cache, a plain token 7.8 and 8.2 ms -> 3.3 and 3.0
DRAFT_FALLBACK_BELOW = 3.0


def expert_tensor_id(name):
    return tensor_id(name, ".experts.switch_glu.")


def moe_layers(model):
    """[(layer index, switch module, router)] of the MoE layers (none in the dense sizes)."""
    return [(i, l.experts.switch_glu, l.router) for i, l in enumerate(model.layers) if getattr(l, "enable_moe", False)]


def top_k(router):
    return router.config.top_k_experts


def correction_bias(router):
    return np.zeros(router.per_expert_scale.shape[0], np.float32)  # no selection bias: the cache bonus only


def _norm(router, x):
    return mx.fast.rms_norm(x, router.scale * router._root_size, router.eps)


def route_with_bias(router, x, bias):
    """Router.__call__ with `bias` added to the logits for the selection; the weights come from the plain logits."""
    logits = router.proj(_norm(router, x))
    k = top_k(router)
    sel = logits if bias is None else logits.astype(mx.float32) + bias
    idx = mx.stop_gradient(mx.argpartition(sel, kth=-k, axis=-1)[..., -k:])
    w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    return idx, w * router.per_expert_scale[idx]


def router_weight32(router):
    return linear_weight32(router.proj)


def guess_experts(router, w32, x, k=None):
    """Likely experts of this router's layer from a residual stream x (the prompt read-ahead): the k best logits."""
    scores = _norm(router, x.reshape(-1, x.shape[-1])).astype(mx.float32) @ w32.T
    k = k or top_k(router)
    return mx.argpartition(-scores, k - 1, axis=-1)[:, :k]


def _router_call(self, x):
    c = self._off
    if x.size // x.shape[-1] > 1 and not c.owner.verifying:  # prompt: the model's routing; x is kept for the read-ahead guess of the next layer
        c.router_x = x
        return self._offload_base.__call__(self, x)
    if c.layer == c.owner.order[0]:
        c.owner.start_token(x)
    return route_with_bias(self, x, getattr(self, "_bias32", None))


def _experts_call(self, x, top_k_indices, top_k_weights):
    sw = self.switch_glu
    c = sw._off
    if x.size // x.shape[-1] > 1 and not c.owner.verifying:
        guess_x, c.router_x = getattr(c, "router_x", None), None
        y = c.owner.prompt_layer(c, sw, x, top_k_indices, guess_x)
        return (mx.expand_dims(top_k_weights, -1) * y).sum(-2)
    y, w = c.owner.decode_layer(c, sw, x, top_k_indices, top_k_weights)
    out = (mx.expand_dims(w, -1) * y).sum(-2)
    mx.async_eval(out)  # the GPU starts this layer while Python builds the next
    return out


def patch_offload(off, model):
    for i, sw, router in moe_layers(model):
        router._off = sw._off
        swap_class(router, _router_call)
        swap_class(model.layers[i].experts, _experts_call)


def _tap_call(self, *args, **kw):
    out = self._offload_base.__call__(self, *args, **kw)
    self._tap[0].put(self._tap[1], out[0])
    return out


def draft_hooks(model, draft, taps):
    """Speculative decoding: the draft reads the outputs of its target layers (the residual stream after layer i, as
    the reference implementation's hidden_states[i + 1]); returns the draft's input embedding (the target's, with its
    scale) and output head (the tied embedding; the final softcap does not change the greedy choice)."""
    inner = getattr(model, "language_model", model).model
    layers = inner.layers
    if draft.feature_size != len(draft.layer_ids) * layers[0].self_attn.o_proj.weight.shape[0]:
        raise ValueError("this draft was made for a target with another hidden size")
    for slot, i in enumerate(draft.layer_ids):
        object.__setattr__(layers[i], "_tap", (taps, slot))
        swap_class(layers[i], _tap_call)
    return (lambda ids: inner.embed_tokens(ids) * inner.embed_scale), inner.embed_tokens.as_linear
