"""Raon-1 mini with its DFlash2 draft: keep the generator's KV cache and draft context from one request to the next,
so a later turn that starts with the earlier conversation processes only the new text (as plain decoding does).

The generator (the model package's DFlash2Generator) builds a new cache and clears the draft for every request. Here
the engine passes the cache in (resumed) and, when it already holds the first `start` ids, the prompt pass runs on the
rest only. The draft keeps its context; its positions continue from `start`.

A round can accept draft tokens past the end of the answer (an end-of-sequence token or the token limit inside the
round). TurnEnd cuts such a round at the end, so the cache holds exactly the request's ids and the answer's tokens
but the last one, and the draft context is added (not left in a prebuilt state). The yielded tokens are the same."""
from contextlib import contextmanager


class TurnEnd:
    """Wraps the generator's acceptance: `remaining` is how many more tokens the request takes (None: off)."""

    def __init__(self, gen):
        self.eos, self.remaining = set(), None
        for name in ("_accept_greedy", "_accept_sampling"):
            setattr(gen, name, self._wrap(getattr(gen, name)))

    def _wrap(self, accept):
        def accept_to_end(logits, prop, toks, feats, *rest):
            acc, nxt, pre, *tail = accept(logits, prop, toks, feats, *rest)
            if self.remaining is None:
                return (acc, nxt, pre, *tail)
            new = toks[1:acc + 1] + [nxt]
            end = next((i for i, t in enumerate(new) if t in self.eos), len(new) - 1)
            end = min(end, self.remaining - 1)
            if end < len(new) - 1:  # an accepted draft token ends the answer: keep the rows before it
                acc, nxt = end, new[end]
            if nxt in self.eos or end + 1 >= self.remaining:  # the request ends in this round
                pre = None  # the stream then adds this round's rows to the draft context itself
            return (acc, nxt, pre, *tail)

        return accept_to_end


@contextmanager
def resumed(gen, cache, start):
    """gen.stream on `cache`. start > 0: the cache holds the request's first `start` ids, the draft context their
    features; the prompt pass runs on the rest (the package's own prompt pass, with absolute positions)."""
    model, draft = gen.model, gen.draft
    patched = [(model, "make_cache", lambda: cache)]
    if start:
        base = type(gen)._prefill.__get__(gen)

        def rest(ids, c):
            logits, feats, offset = base(ids[start:], c)
            return logits, feats, offset + start

        # the effort was set when the cache was made (a different effort starts a new cache); the package's check
        # compares its float32 copy with the float and can refuse the same effort
        patched += [(draft, "reset", lambda: None), (gen, "_prefill", rest),
                    (model, "set_reasoning_effort", lambda cache, effort: None)]
    saved = [(obj, name, obj.__dict__.get(name)) for obj, name, _ in patched]
    for obj, name, value in patched:
        object.__setattr__(obj, name, value)
    try:
        yield
    finally:
        for obj, name, value in saved:
            if value is None:
                object.__delattr__(obj, name)
            else:
                object.__setattr__(obj, name, value)


def cached_length(model, cache):
    """Positions in the cache (an attention layer's offset)."""
    for layer, c in zip(model.model.layers, cache):
        if not layer.is_linear:
            return c.offset
    raise ValueError("no attention layer cache")
