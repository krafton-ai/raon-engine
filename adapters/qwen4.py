"""Qwen4 MoE (Qwen4-35B-A3B) with the vendored mlx-lm qwen4_exp model code (vendor/README.md). Fully in memory by
default; with an expert cache size the routed experts stay on disk with a cache in memory (offload.py,
affine_moe.py). Text only: the MTP head and the vision tower are not loaded.

SparseMoeBlock routes inline (float32 gate, top-8 of the raw logits, softmax of the eight) and adds a shared expert
gated by sigmoid(shared_expert_gate). The offload replaces the block's call: the cache bonus is added to the logits
for the selection only, the routed experts run on the cache slots (decode) or a scratch buffer (prompts), and the
shared expert is unchanged.

With the offload the token embedding and the n-gram PLE tables (16 hash tables of about 10M rows in layer 1, 10.7
GiB) also stay on disk (use_disk_tables): each call hashes its n-grams on the host and reads the rows it needs."""
import os
from pathlib import Path

import numpy as np
import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from adapters.resident import *  # noqa: F401,F403
from adapters.affine_moe import *  # noqa: F401,F403
from adapters.affine_moe import linear_weight32, swap_class, tensor_id
from embedding import DiskQuantizedEmbedding, DiskQuantizedTable, _EmbedModule, dequantize_rows, read_rows, tensor_index

NAME = "Qwen4 MoE"
MODEL_TYPES = ("qwen4_moe", "qwen4_exp")
REPO = "mlx-community/Qwen4-35B-A3B-4bit-text"
REVISION = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"  # pinned default revision
SIZE_GB = 31.3
# expert cache: bonus added to the router's raw logits of cached experts (selection only). Not yet calibrated against
# quality: 0.1 is about 2x (Gemma 4) and 4x (Qwen4) the median gap between the 8th and 9th logit of a decode token;
# a sweep of 0 to 0.5 on one conversation at 6 and 8 GiB showed no clear quality trend (multi-model-20261209 study)
TURBO_BETA = 0.1
# expert cache slots per MoE layer (positions 0..39) for each cache size in GiB (Qwen4-35B-A3B only: the plans
# apply when the model has these MoE layers, experts and record bytes; other sizes split evenly): more slots where
# the routing weight of the experts a token would miss is larger, simulated on the routing of 128 prompts that
# are not the evaluation prompts (multi-model-20261209 study, run 20261209-2012-cache-plans). Kept only for the sizes
# where, on 64 held-out prompts, neither top-1 nor KL against the model in memory was worse than the even split.
TURBO_CACHE_PLANS_FOR = (40, 256, 1769472)  # (MoE layers, experts per layer, record bytes)
TURBO_CACHE_PLANS = {
    4: (99, 72, 80, 64, 80, 56, 48, 48, 56, 56, 48, 48, 56, 56, 96, 48, 40, 48, 88, 40, 40, 56, 64, 56, 40, 56, 72,
        56, 56, 64, 56, 56, 56, 56, 56, 64, 64, 64, 80, 88),
    6: (144, 112, 128, 88, 112, 88, 64, 72, 88, 80, 64, 72, 96, 96, 144, 64, 64, 72, 120, 48, 56, 72, 104, 96, 56, 80,
        112, 80, 88, 96, 96, 72, 80, 88, 96, 104, 104, 96, 120, 128),
    8: (176, 152, 160, 120, 144, 128, 88, 104, 120, 126, 88, 112, 120, 136, 184, 88, 88, 104, 168, 64, 64, 104, 144,
        128, 72, 104, 144, 104, 112, 136, 120, 104, 112, 120, 120, 136, 128, 112, 152, 168),
    10: (200, 176, 184, 144, 176, 160, 112, 136, 152, 152, 120, 136, 152, 160, 216, 120, 112, 136, 200, 88, 88, 144,
         184, 160, 104, 136, 168, 140, 152, 168, 160, 144, 136, 152, 152, 168, 160, 152, 176, 192),
}
# speculative decoding (--draft): RadixArk's DFlash2 draft for Qwen4-35B-A3B (bf16, 0.79 GB, block 8)
DRAFT_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REVISION = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"  # pinned default revision
# tokens per round below which the draft pauses (specdec.Speculator): M4 Max, 2026-12-09 exclusive bench (40 prompts x
# 3), 8 GiB cache: a round took 35.0 ms (tables on disk) and 32.0 ms (tables in memory), a plain token 14.1 and
# 13.1 ms -> 2.5 both
DRAFT_FALLBACK_BELOW = 2.5


def load(pkg, lazy=False):
    from mlx_lm.utils import load_model, load_tokenizer
    from vendor.mlx_lm_qwen4.qwen4_exp import Model, ModelArgs

    model, config = load_model(Path(pkg), lazy, get_model_classes=lambda config: (Model, ModelArgs))
    if os.environ.get("RAON_QWEN4_FUSE", "1") != "0":
        use_one_token_fusions(model)
    return model, load_tokenizer(Path(pkg), eos_token_ids=config.get("eos_token_id"))


def use_one_token_fusions(model):
    """Fewer small GPU kernels per decoded token, without custom kernels (RAON_QWEN4_FUSE=0: off).
    The router multiplies a float32 input by its bf16 weight, which casts the weight to float32 at every token: the
    float32 weight is made once here instead (same products, +42 MB). The hyper-connection mixers and the stream
    injection (about a third of a token's kernels, all small) run as mx.compile graphs for one-token calls, which
    fuses their element-wise steps; calls of several rows (prompts, draft verifies) keep the plain code."""
    from vendor.mlx_lm_qwen4.qwen4_exp import layers as L

    for layer in model.layers:
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and "scales" not in gate and gate.weight.dtype != mx.float32:
            gate.weight = gate.weight.astype(mx.float32)
    if getattr(L.GatedResidual, "one_token_compiled", False):
        return
    call, inject = L.GatedResidual.__call__, L._inject
    inject_one = mx.compile(inject)

    def mixer(self, hyper):
        if hyper.size != hyper.shape[-1]:
            return call(self, hyper)
        fn = self.__dict__.get("_one_token")
        if fn is None:
            fn = mx.compile(lambda h: call(self, h))
            object.__setattr__(self, "_one_token", fn)
        return fn(hyper)

    def injection(hyper, x, scale):
        return inject_one(hyper, x, scale) if hyper.size == hyper.shape[-1] else inject(hyper, x, scale)

    mixer.one_token_compiled = True
    L.GatedResidual.__call__, L._inject = mixer, injection


def expert_tensor_id(name):
    return tensor_id(name, ".mlp.switch_mlp.")


def moe_layers(model):
    """[(layer index, switch module, MoE block)] of the MoE layers (the block holds the router)."""
    return [(i, l.mlp.switch_mlp, l.mlp) for i, l in enumerate(model.layers) if hasattr(getattr(l, "mlp", None), "switch_mlp")]


def top_k(moe):
    return moe.top_k


def correction_bias(moe):
    return np.zeros(moe.gate.weight.shape[0], np.float32)  # no selection bias: the cache bonus only


def route_with_bias(moe, x, bias):
    """SparseMoeBlock's routing with `bias` added to the logits for the selection; weights from the plain logits."""
    logits = moe.gate(x.astype(mx.float32))
    sel = logits if bias is None else logits + bias
    idx = mx.stop_gradient(mx.argpartition(-sel, moe.top_k - 1, axis=-1)[..., : moe.top_k])
    return idx, mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)


def router_weight32(moe):
    return linear_weight32(moe.gate)


def guess_experts(moe, w32, x, k=None):
    """Likely experts of this block's layer from input x (the prompt read-ahead): the k best logits."""
    scores = x.reshape(-1, x.shape[-1]).astype(mx.float32) @ w32.T
    k = k or moe.top_k
    return mx.argpartition(-scores, k - 1, axis=-1)[:, :k]


def _moe_call(self, x):
    sw = self.switch_mlp
    c = sw._off
    decode = x.size // x.shape[-1] == 1 or c.owner.verifying
    if decode:
        if c.layer == c.owner.order[0]:
            c.owner.start_token(x)
        idx, w = route_with_bias(self, x, getattr(self, "_bias32", None))
        y, w = c.owner.decode_layer(c, sw, x, idx, w)
    else:
        idx, w = route_with_bias(self, x, None)
        y = c.owner.prompt_layer(c, sw, x, idx)
    out = (y * w[..., None]).sum(axis=-2).astype(x.dtype)
    out = out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
    if decode:
        mx.async_eval(out)  # the GPU starts this layer while Python builds the next
    return out


def patch_offload(off, model):
    for _, _, moe in moe_layers(model):
        swap_class(moe, _moe_call)


def use_disk_tables(model, pkg):
    """Expert offload: the token embedding and the n-gram PLE tables are read from the package files row by row
    instead of held in memory (11.0 GiB less). The rows are the file's bytes and are dequantized as the model does, so
    the outputs are the same bits. Must run before anything evaluates the weights. The rows of a token are only known
    once the token is on the host, so a decode step cannot be submitted from a token still on the GPU (a pipelined
    decode needs the tables in memory: resident_tables)."""
    index = tensor_index(pkg)
    for i, layer in enumerate(model.layers):
        if layer.ple is None:
            continue
        ng = layer.ple.ple_embedding
        p = f"model.layers.{i}.ple.ple_embedding.ngram_embedding"
        tables = [DiskQuantizedTable(index, f"{p}.{h}", e) for h, e in enumerate(ng.ngram_embedding)]
        if len({(t.group_size, t.bits, t.mode, t.parts[0].shape[1]) for t in tables}) != 1:
            raise ValueError(f"{p}: the n-gram tables differ in quantization or width")
        object.__setattr__(ng, "_disk", (tables, np.array(ng._mults), np.array(ng._sizes)))
        ng.ngram_embedding = []  # the parameters go: nothing loads the 10.7 GiB
        swap_class(ng, _ngram_call)
    emb = model.model.embed_tokens
    if not getattr(model.args.text, "tie_word_embeddings", False) and "scales" in emb:
        model.model.embed_tokens = _EmbedModule(DiskQuantizedEmbedding(index, "model.embed_tokens", emb))
    return True


def ngram_rows(ng, ids, cache=None):
    """The rows of each n-gram table that NGramEmbedding.__call__ looks up for ids, [batch, tokens, tables], hashed on
    the host (numpy int64, the same integer steps as the model code); updates cache[3] (the `token ^ eos` history) as
    the model code does."""
    tables, mults, sizes = ng._disk
    n, eos, k = ng.ngram_size, ng.eos_token_id, ng.heads_per_ngram
    if cache is not None and cache.lengths is not None:
        raise ValueError("n-gram tables on disk: padded batches are not supported")
    new = np.array(ids)  # host token ids (a pending id is waited for here)
    if cache is not None and cache[3] is not None:
        prev = np.array(cache[3]) ^ eos
    else:
        prev = np.full((new.shape[0], n - 1), eos, new.dtype)
    history = np.concatenate([prev, new], axis=1)
    if cache is not None:
        cache[3] = mx.array(history[:, -(n - 1):] ^ eos)
    h, t = history.astype(np.int64), new.shape[1]
    tokens = [h[:, n - 1:], h[:, n - 2:n - 2 + t]]  # x[t], x[t-1], ...; older tokens past an EOS read as EOS
    for s in range(2, n):
        tokens.append(np.where(tokens[-1] == eos, eos, h[:, n - 1 - s:n - 1 - s + t]))
    mixed, rows = tokens[0] * mults[0], []
    for s in range(1, n):
        mixed = mixed ^ (tokens[s] * mults[s])
        rows.append(mixed[..., None] % sizes[(s - 1) * k:s * k])
    return np.concatenate(rows, axis=-1)


def _ngram_call(self, ids, cache=None):
    """NGramEmbedding.__call__ with the rows read from disk: the 16 tables' rows of a token are joined and
    dequantized in one call (each group of 64 values is dequantized alone, so the output is the model's)."""
    tables = self._disk[0]
    rows = ngram_rows(self, ids, cache)
    flat = rows.reshape(-1, len(tables))
    parts = read_rows([(tb, flat[:, j]) for j, tb in enumerate(tables)])
    out = dequantize_rows(tables[0], [np.concatenate([p[i] for p in parts], axis=-1) for i in range(3)])
    return out.reshape(*rows.shape[:2], -1)


def _tap_call(self, hyper):
    out = self._offload_base.__call__(self, hyper)
    self._tap[0].put(self._tap[1], out[0])
    return out


def draft_hooks(model, draft, taps):
    """Speculative decoding: the feature of target layer i is the input of layer i + 1's attention (its attention
    hyper-connection's merge of the four streams), as SGLang's and oMLX's Qwen4 DFlash captures; returns the draft's
    input embedding and output head (the target's)."""
    layers = model.layers
    if draft.feature_size != len(draft.layer_ids) * model.args.text.hidden_size:
        raise ValueError("this draft was made for a target with another hidden size")
    for slot, i in enumerate(draft.layer_ids):
        mix = layers[i + 1].attn_hyper_connection
        object.__setattr__(mix, "_tap", (taps, slot))
        swap_class(mix, _tap_call)
    return model.model.embed_tokens, model.lm_head


# Speculative decoding: a verify call runs several rows through the recurrent layers; when only the first rows are
# kept, their states are recomputed from what the call recorded: a convolution state is the window of its input that
# ends at the last kept row, the gated delta state is the recurrence run again over the kept rows' inputs (no
# projections), and the n-gram history is the kept tokens.
_REC = None


def _install_recorder():
    from vendor.mlx_lm_qwen4.qwen4_exp import layers as L
    if getattr(L, "_raon_recorder", False):
        return
    keep_last, delta = L._keep_last, L.gated_delta_update

    def _keep_last(x, *, n, lengths):
        out = keep_last(x, n=n, lengths=lengths)
        if _REC is not None:
            _REC[id(out)] = ("window", out, x, n)
        return out

    def _gated_delta_update(q, k, v, **kw):
        out, state = delta(q, k, v, **kw)
        if _REC is not None:
            _REC[id(state)] = ("delta", state, (q, k, v), kw)
        return out, state

    L._keep_last, L.gated_delta_update, L._raon_recorder = _keep_last, _gated_delta_update, True
    L._raon_delta = delta


class RecurrentRows:
    """Records a verify call's recurrent inputs (a context manager around the call); keep(n, ids) then leaves every
    recurrent cache as after only its first n rows (ids: their tokens)."""

    def __init__(self, model, cache):
        _install_recorder()
        self.model, self.cache = model, cache
        self.before = [list(c.cache) if isinstance(c, ArraysCache) else None for c in cache]

    def __enter__(self):
        global _REC
        _REC = self.rec = {}
        return self

    def __exit__(self, *exc):
        global _REC
        _REC = None

    def keep(self, n, ids):
        from vendor.mlx_lm_qwen4.qwen4_exp import layers as L
        for layer, c, old in zip(self.model.layers, self.cache, self.before):
            if old is None:
                continue
            if c.lengths is not None:
                raise ValueError("speculative decoding: padded batches are not supported")
            for j, a in enumerate(c.cache):
                if layer.ple is not None and j == 3:  # n-gram history: the last tokens, xor eos (as the model keeps it)
                    ng = layer.ple.ple_embedding
                    m = ng.ngram_size - 1
                    prev = old[3] if old[3] is not None else mx.zeros((1, m), mx.int32)
                    new = mx.array([ids], prev.dtype) ^ ng.eos_token_id
                    c.cache[3] = mx.concatenate([prev, new], axis=1)[:, -m:]
                    continue
                kind, _, x, arg = self.rec[id(a)]
                if kind == "window":  # x = the state before the call joined with the call's rows
                    c.cache[j] = mx.contiguous(x[:, n:n + arg])
                else:
                    q, k, v = x
                    kw = dict(arg, a=arg["a"][:, :n], b=arg["b"][:, :n], mask=None)
                    c.cache[j] = L._raon_delta(q[:, :n], k[:, :n], v[:, :n], **kw)[1]
