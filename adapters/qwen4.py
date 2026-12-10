"""Qwen4 MoE (Qwen4-35B-A3B) with the vendored mlx-lm qwen4_exp model code (vendor/README.md). Fully in memory by
default; with an expert cache size the routed experts stay on disk with a cache in memory (offload.py,
affine_moe.py). Text only: the MTP head and the vision tower are not loaded.

SparseMoeBlock routes inline (float32 gate, top-8 of the raw logits, softmax of the eight) and adds a shared expert
gated by sigmoid(shared_expert_gate). The offload replaces the block's call: the cache bonus is added to the logits
for the selection only, the routed experts run on the cache slots (decode) or a scratch buffer (prompts), and the
shared expert is unchanged.

With the offload the token embedding and the n-gram PLE tables (16 hash tables of about 10M rows in layer 1, 10.7
GiB) also stay on disk (use_disk_tables): each call hashes its n-grams on the host and reads the rows it needs."""
from pathlib import Path

import numpy as np
import mlx.core as mx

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


def load(pkg, lazy=False):
    from mlx_lm.utils import load_model, load_tokenizer
    from vendor.mlx_lm_qwen4.qwen4_exp import Model, ModelArgs

    model, config = load_model(Path(pkg), lazy, get_model_classes=lambda config: (Model, ModelArgs))
    return model, load_tokenizer(Path(pkg), eos_token_ids=config.get("eos_token_id"))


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
    decode = x.size // x.shape[-1] == 1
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
