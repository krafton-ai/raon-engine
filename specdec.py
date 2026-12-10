"""Speculative decoding with a public block draft for the models that run with their own MLX code: Gemma 4 26B-A4B
with z-lab's DFlash draft, Qwen4 35B-A3B with RadixArk's DFlash2 draft. Greedy only (a sampled request decodes
plainly). Raon-1 mini keeps its own DFlash2 generator (adapters/raon.py).

A round: the draft reads the target's hidden states (taps) at the positions it has not seen yet and proposes a block
of tokens after the newest token in one forward ([token, mask, ..., mask]); the target runs the token and the
proposals as one multi-row call (the verify) and the engine yields the target's own greedy tokens of those rows up to
the first proposal that differs. The rows after the last yielded token are taken back out of the target's cache
(keep_rows): KV caches are cut back, a sliding window (whose multi-row update leaves its arrays in temporal order) is
cut at its end, and the recurrent states of Qwen4 MoE are recomputed for the kept rows from the inputs the verify
recorded (adapters/qwen4.py). The draft only changes which rows are verified, never which tokens come out: they are
the target's greedy tokens of a multi-row call, which can differ from one-row decode calls only by the order of the
float reductions (a near tie of the top two logits can flip).

Draft checkpoints are the published bf16 files (qwen3-style draft layers; DFlash2 adds grouped dynamic convolutions
around attention and MLP and a candidate selector). The draft's linears are quantized to affine 4-bit (group 64) at
load unless draft_bits is None; this only changes the proposals."""
import json, os
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache, RotatingKVCache

DRAFT_BITS = 4  # draft linears quantized at load (affine, group 64); None keeps bf16
CHECK_ROUNDS, FALLBACK_TOKENS, FALLBACK_MAX = 4, 32, 256  # acceptance fallback (Speculator), as Raon-1 mini's generator


class Taps:
    """Hidden states of the target layers the draft reads, filled by the adapter's hooks while `on`."""

    def __init__(self, n):
        self.on, self.got = False, [None] * n

    def put(self, slot, h):
        if self.on:
            self.got[slot] = h

    def take(self):
        """The rows of the last target call, [rows, n * hidden]."""
        if any(h is None for h in self.got):
            raise RuntimeError("draft taps: a target layer was not captured")
        f = mx.concatenate(self.got, axis=-1)
        self.got = [None] * len(self.got)
        return f.reshape(-1, f.shape[-1])


class _Conv(nn.Module):
    """DFlash2's grouped dynamic convolution over the block rows (taps along the block, zero before its start)."""

    def __init__(self, dim, taps, group):
        super().__init__()
        self.taps, self.group = taps, group
        self.base_kernel = mx.zeros((2, taps, dim))
        self.kernel_projection = nn.Linear(dim, 2 * taps * (dim // group), bias=False)

    def _conv(self, x, dyn, base):
        n, g = x.shape[1], x.shape[-1] // self.group
        blocks = x.reshape(1, n, g, self.group)
        dyn = dyn.reshape(1, n, self.taps, g, 1)
        out = mx.zeros_like(blocks)
        for t in range(self.taps):
            v = blocks if t == 0 else mx.concatenate([mx.zeros_like(blocks[:, :t]), blocks[:, :-t]], axis=1)
            out = out + base[t].reshape(1, 1, g, self.group).astype(x.dtype) * v + dyn[:, :, t] * v
        return out.reshape(x.shape)

    def prepare(self, x):
        dyn = self.kernel_projection(x).reshape(*x.shape[:-1], 2, self.taps, -1)
        return self._conv(x, dyn[..., 0, :, :], self.base_kernel[0]), dyn[..., 1, :, :]

    def finish(self, x, dyn):
        return self._conv(x, dyn, self.base_kernel[1])


class _Attention(nn.Module):
    def __init__(self, cfg, window, causal):
        super().__init__()
        d, hd = cfg["hidden_size"], cfg["head_dim"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], hd
        self.window, self.causal = window, causal
        self.q_proj = nn.Linear(d, self.nh * hd, bias=False)
        self.k_proj = nn.Linear(d, self.nkv * hd, bias=False)
        self.v_proj = nn.Linear(d, self.nkv * hd, bias=False)
        self.o_proj = nn.Linear(self.nh * hd, d, bias=False)
        self.q_norm = nn.RMSNorm(hd, eps=cfg["rms_norm_eps"])
        self.k_norm = nn.RMSNorm(hd, eps=cfg["rms_norm_eps"])

    def kv(self, x, rope, pos):
        n = x.shape[1]
        k = self.k_norm(self.k_proj(x).reshape(1, n, self.nkv, self.hd)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(1, n, self.nkv, self.hd).transpose(0, 2, 1, 3)
        return rope(k, pos), v

    def __call__(self, x, ctx, rope, pos):
        """x [1, B, d] block rows at positions pos..; ctx (keys, values, first position) of the context."""
        n = x.shape[1]
        q = rope(self.q_norm(self.q_proj(x).reshape(1, n, self.nh, self.hd)).transpose(0, 2, 1, 3), pos)
        k, v = self.kv(x, rope, pos)
        ck, cv, c0 = ctx
        if ck is not None:
            k, v = mx.concatenate([ck, k], axis=2), mx.concatenate([cv, v], axis=2)
        n_ctx = k.shape[2] - n
        mask = None
        if self.causal or self.window is not None:
            qp = pos + mx.arange(n)[:, None]
            kp = mx.concatenate([c0 + mx.arange(n_ctx), pos + mx.arange(n)])[None]
            mask = mx.ones((n, n_ctx + n), dtype=mx.bool_)
            if self.causal:
                mask = mask & (kp <= qp)
            if self.window is not None:
                mask = mask & (qp - kp < self.window) & (kp - qp < self.window)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd ** -0.5, mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(1, n, -1))


class _MLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self, cfg, window, causal, conv):
        super().__init__()
        d = cfg["hidden_size"]
        self.self_attn = _Attention(cfg, window, causal)
        self.mlp = _MLP(d, cfg["intermediate_size"])
        self.input_layernorm = nn.RMSNorm(d, eps=cfg["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(d, eps=cfg["rms_norm_eps"])
        if conv:
            self.attention_conv = _Conv(d, *conv)
            self.mlp_conv = _Conv(d, *conv)
        self.conv = bool(conv)

    def __call__(self, x, ctx, rope, pos):
        if not self.conv:
            h = x + self.self_attn(self.input_layernorm(x), ctx, rope, pos)
            return h + self.mlp(self.post_attention_layernorm(h))
        y, dyn = self.attention_conv.prepare(self.input_layernorm(x))
        h = x + self.attention_conv.finish(self.self_attn(y, ctx, rope, pos), dyn)
        y, dyn = self.mlp_conv.prepare(self.post_attention_layernorm(h))
        return h + self.mlp_conv.finish(self.mlp(y), dyn)


class _Selector(nn.Module):
    """DFlash2's candidate selector: the top_k candidates of each row rescored with a low-rank edge to the token
    chosen before it (greedy chain)."""

    def __init__(self, cfg):
        super().__init__()
        v, r = cfg["vocab_size"], cfg["dflash_config"]["selector_rank"]
        self.top_k = cfg["dflash_config"]["selector_top_k"]
        self.predecessor_codebook = mx.zeros((v, r), mx.bfloat16)
        self.successor_codebook = mx.zeros((v, r), mx.bfloat16)
        self.hidden_projection = nn.Linear(cfg["hidden_size"], r, bias=False)

    def __call__(self, h, logits, first):
        cand = mx.argpartition(-logits, self.top_k - 1, axis=-1)[:, : self.top_k]
        unary = mx.take_along_axis(logits, cand, axis=-1).astype(mx.float32)
        hid = self.hidden_projection(h)
        prev, out = first, []
        for s in range(h.shape[0]):
            pred = (self.predecessor_codebook[prev] * hid[s]).astype(mx.float32)
            score = unary[s] + self.successor_codebook[cand[s]].astype(mx.float32) @ pred
            prev = cand[s, mx.argmax(score)]
            out.append(prev)
        return mx.stack(out)


class Draft(nn.Module):
    """A DFlash (z-lab, v1) or DFlash2 (RadixArk) draft checkpoint. Its context is the target's hidden states of the
    positions before the block, projected (fc, hidden_norm) and turned into each layer's keys and values once."""

    def __init__(self, path, bits=DRAFT_BITS):
        super().__init__()
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        dc = cfg.get("dflash_config", {})
        self.layer_ids = tuple(dc["target_layer_ids"])
        self.mask_id = int(dc["mask_token_id"])
        self.block = int(dc.get("block_size", cfg.get("block_size", 16)))
        self.dflash2 = "DFlash2DraftModel" in (cfg.get("architectures") or [])
        d = self.hidden = cfg["hidden_size"]
        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        theta = cfg.get("rope_theta", rope.get("rope_theta", 10000.0))
        if rope.get("rope_type", "default") != "default" or rope.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError(f"{path}: unsupported draft rope {rope}")
        self._rope = lambda x, pos: mx.fast.rope(x, cfg["head_dim"], traditional=False, base=theta, scale=1.0,
                                                 offset=pos)
        types = cfg.get("layer_types") or ["full_attention"] * cfg["num_hidden_layers"]
        causal = cfg.get("is_causal")
        conv = (dc["conv_kernel_size"], dc["conv_group_size"]) if self.dflash2 else None
        # as the reference implementation: a sliding layer is causal unless the config says otherwise
        self.windows = [cfg["sliding_window"] if t == "sliding_attention" else None for t in types]
        self.layers = [_Layer(cfg, w, (w is not None) if causal is None else bool(causal), conv) for w in self.windows]
        self.feature_size = cfg.get("target_hidden_size", d) * len(self.layer_ids)  # taps of the target, joined
        self.fc = nn.Linear(self.feature_size, d, bias=False)
        self.hidden_norm = nn.RMSNorm(d, eps=cfg["rms_norm_eps"])
        self.norm = nn.RMSNorm(d, eps=cfg["rms_norm_eps"])
        if self.dflash2:
            self.candidate_selector = _Selector(cfg)
        self.load_weights(list(mx.load(str(path / "model.safetensors")).items()))
        if bits:
            nn.quantize(self, group_size=64, bits=bits, class_predicate=lambda _, m: isinstance(m, nn.Linear))
        mx.eval(self.parameters())
        self.reset(0)

    def reset(self, pos):
        """Forget the context; the next features given are those of target position `pos` on."""
        self.ctx = [(None, None, pos) for _ in self.layers]
        self.end = pos

    def add_context(self, feats):
        """feats [n, taps * target hidden]: the target's taps at positions end .. end + n - 1."""
        n = feats.shape[0]
        if n == 0:
            return
        h = self.hidden_norm(self.fc(feats[None].astype(mx.bfloat16)))
        out = []
        for layer, w, (ck, cv, c0) in zip(self.layers, self.windows, self.ctx):
            k, v = layer.self_attn.kv(h, self._rope, self.end)
            if ck is not None:
                k, v = mx.concatenate([ck, k], axis=2), mx.concatenate([cv, v], axis=2)
            else:
                c0 = self.end
            if w is not None and k.shape[2] > w - 1:  # a block row sees at most w - 1 context positions
                c0 += k.shape[2] - (w - 1)
                k, v = k[:, :, -(w - 1):], v[:, :, -(w - 1):]
            out.append((k, v, c0))
        self.ctx = out
        self.end += n

    def propose(self, first, n, embed, head):
        """n draft ids (lazy, uint32 [n]) after token `first` at target position self.end."""
        ids = mx.array([[first] + [self.mask_id] * n])
        x = embed(ids).astype(mx.bfloat16)
        for layer, ctx in zip(self.layers, self.ctx):
            x = layer(x, ctx, self._rope, self.end)
        h = self.norm(x)[0, 1:]
        logits = head(h[None])[0]
        if not self.dflash2:
            return mx.argmax(logits, axis=-1).astype(mx.uint32)
        return self.candidate_selector(h, logits, mx.array(first)).astype(mx.uint32)


def keep_rows(cache, drop):
    """Take the last `drop` rows of a multi-row call back out of the attention caches (recurrent states: the
    adapter's keep_states). A sliding window's multi-row update leaves its arrays in temporal order with the rows at the
    end, so cutting them there gives the arrays a one-row step after the kept rows expects."""
    if drop <= 0:
        return
    for c in cache:
        for c in getattr(c, "caches", (c,)):
            if isinstance(c, ArraysCache):
                continue
            c.trim(drop)
            if isinstance(c, RotatingKVCache) and c.keys is not None and c.keys.shape[2] > c._idx:
                c.keys, c.values = c.keys[..., : c._idx, :], c.values[..., : c._idx, :]


class Speculator:
    """The draft bound to a target model (adapter draft_hooks): its taps, input embedding and head, and the draft
    context, which follows the engine's KV cache: draft.end is the number of target positions it has read."""

    def __init__(self, model, ad, path, bits=DRAFT_BITS):
        self.draft = Draft(path, bits)
        self.taps = Taps(len(self.draft.layer_ids))
        self.embed, self.head = ad.draft_hooks(model, self.draft, self.taps)
        self.rounds = 0
        # proposals verified per round (the draft always proposes a whole block): a verify row costs more than the
        # chance that it is accepted gains when the family sets fewer
        self.k = min(getattr(ad, "DRAFT_VERIFY", self.draft.block - 1), self.draft.block - 1)
        # acceptance fallback, as Raon-1 mini's DFlash2 generator: after CHECK_ROUNDS rounds, when the running average
        # (0.7 old + 0.3 new) of tokens per round is below fallback_below, decode plainly for FALLBACK_TOKENS tokens
        # (doubled up to 256 while it stays low), then draft again. The family sets the level where a round costs as
        # much as the tokens it yields would cost one by one; RAON_FALLBACK_BELOW overrides it (0 = never).
        self.fallback_below = float(os.environ.get("RAON_FALLBACK_BELOW", getattr(ad, "DRAFT_FALLBACK_BELOW", 0.0)))

    @contextmanager
    def capture(self):
        self.taps.on = True
        try:
            yield
        finally:
            self.taps.on = False

    def sync(self, pos):
        """Before a request: the draft context must end where the reused KV cache ends, else it starts over there."""
        if self.draft.end != pos:
            self.draft.reset(pos)

    def feed(self, keep=None):
        """Give the draft the taps of the last captured target call (its first `keep` rows); returns arrays to
        evaluate."""
        f = self.taps.take()
        self.draft.add_context(f if keep is None else f[:keep])
        return [a for k, v, _ in self.draft.ctx if k is not None for a in (k, v)]
