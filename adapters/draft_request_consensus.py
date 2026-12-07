"""Reuse matching continuations from the current response in greedy decoding."""
from collections import deque
from functools import wraps

import mlx.core as mx


def _matching_continuation(history, width):
    suffix = history[-width:]
    continuation = None
    matches = 0
    for end in range(width, len(history) - 6):
        if history[end - width:end] != suffix:
            continue
        following = history[end:end + 7]
        if continuation is not None and following != continuation:
            return None
        continuation = following
        matches += 1
    if matches >= 2:
        return continuation
    return None


def use_request_consensus(generator):
    draft = generator.draft
    request, accept = generator._stream, generator._accept_greedy
    verify = generator._propose_and_verify
    history = None
    remaining = 0
    streak = 0

    @wraps(request)
    def run(ids, max_tokens, eos, sampling, effort=None):
        nonlocal history, remaining, streak
        if len(ids) <= draft.window or (sampling is not None and not sampling.greedy):
            yield from request(ids, max_tokens, eos, sampling, effort)
            return
        history = deque(maxlen=512)
        remaining, streak = max_tokens, 0
        try:
            for token in request(ids, max_tokens, eos, sampling, effort):
                history.append(token)
                remaining -= 1
                yield token
        finally:
            history = None

    @wraps(accept)
    def greedy(logits, proposal, tokens, features, *rest):
        nonlocal streak
        result = accept(logits, proposal, tokens, features, *rest)
        if history is not None:
            streak = streak + 1 if len(tokens) == 8 and result[0] == 7 else 0
        return result

    @wraps(verify)
    def propose(cache, bonus, position, ema, prebuilt):
        if (history is not None and remaining >= 8 and streak > 0
                and prebuilt is not None and prebuilt[1] == 8
                and generator._block_for(ema) == 8):
            prefix = list(history)
            continuation = _matching_continuation(prefix, 4) if streak >= 3 else None
            if continuation is None:
                continuation = _matching_continuation(prefix, 2)
            if continuation is not None:
                draft.set_state(prebuilt[-1])
                draft.block = 8
                mx.async_eval(draft.k_ctx, draft.v_ctx)
                tokens = [bonus, *continuation]
                return (continuation, tokens) + generator._verify(cache, tokens)
        return verify(cache, bonus, position, ema, prebuilt)

    generator._stream = run
    generator._accept_greedy = greedy
    generator._propose_and_verify = propose
