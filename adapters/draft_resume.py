"""Raon-1 mini with its DFlash2 draft: a later turn that starts with the earlier prompt processes only the rest
(the earlier answer and the new message), instead of the whole conversation again.

The generator (the model package's DFlash2Generator) builds a new cache and clears the draft for every request. Here
the engine passes the cache in (resumed). PromptMark keeps a copy of the cache and of the draft's context as they are
at the end of the prompt (before the first draft round, with the package's own _snapshot), so the next turn goes back
there and runs the earlier answer through the prompt pass: the cache then holds what processing the whole
conversation as a prompt holds (up to where the prompt pieces are cut), not the answer's rows as the multi-row
verify wrote them (measured: those differ more from a prompt pass than the plain decode's rows do)."""
from contextlib import contextmanager


class PromptMark:
    """Wraps the generator's round: on a request's first round, `mark` = (cache snapshot, draft state)."""

    def __init__(self, gen):
        self.armed, self.mark = False, None
        round_ = gen._propose_and_verify

        def first_round_marks(cache, *args):
            if self.armed:
                self.armed = False
                self.mark = gen._snapshot(cache), gen.draft.state()
            return round_(cache, *args)

        gen._propose_and_verify = first_round_marks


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
