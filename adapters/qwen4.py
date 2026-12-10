"""Qwen4 MoE (Qwen4-35B-A3B) with the vendored mlx-lm qwen4_exp model code (vendor/README.md). Fully in memory by
default; with an expert cache size the routed experts stay on disk with a cache in memory (offload.py,
affine_moe.py). Text only: the MTP head and the vision tower are not loaded.

SparseMoeBlock routes inline (float32 gate, top-8 of the raw logits, softmax of the eight) and adds a shared expert
gated by sigmoid(shared_expert_gate). The offload replaces the block's call: the cache bonus is added to the logits
for the selection only, the routed experts run on the cache slots (decode) or a scratch buffer (prompts), and the
shared expert is unchanged."""
from pathlib import Path

import numpy as np
import mlx.core as mx

from adapters.resident import *  # noqa: F401,F403
from adapters.affine_moe import *  # noqa: F401,F403
from adapters.affine_moe import linear_weight32, swap_class, tensor_id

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
