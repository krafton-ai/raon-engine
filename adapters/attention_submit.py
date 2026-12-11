"""Raon-1 mini plain decoding (one token per step, no draft): submit each RDA, MLA and dense MLP output to the GPU as
soon as its graph is built (mx.async_eval). The GPU then runs the attention while the rest of the layer, the MoE with
its expert reads, is still being encoded on the CPU. Same operations, same bits; measured on M4 Max (8 GiB expert
cache, two-stage head): +1.70 tok/s, 95% interval [+1.49, +2.18], 10 of 10 pairs faster.
ACTIVE is set by the engine's plain decode loop only (not prompts, not the draft's rounds)."""
import mlx.core as mx

ACTIVE = [False]
ENABLED = [True]  # for A/B measurements in one process


def use_attention_submit(G):
    for name in ("RDA", "MLA", "MLP"):
        cls = G.get(name)
        if cls is None or getattr(cls.__call__, "attention_submit", False):
            continue

        def submit(self, *args, _call=cls.__call__, **kw):
            out = _call(self, *args, **kw)
            if ACTIVE[0] and ENABLED[0]:
                arrays = [o for o in (out if isinstance(out, tuple) else (out,)) if isinstance(o, mx.array)]
                if arrays:
                    mx.async_eval(*arrays)
            return out

        submit.attention_submit = True
        cls.__call__ = submit
