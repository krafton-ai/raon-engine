"""Resume sampled speculation sooner when some recent draft proposals passed."""
from collections import deque
from functools import wraps


def use_recent_acceptance_reentry(generator):
    history = deque(maxlen=4)
    original_accept = generator._accept_sampling
    original_chunk = generator._plain_chunk
    original_stream = generator._stream

    @wraps(original_accept)
    def accept(*args, **kwargs):
        result = original_accept(*args, **kwargs)
        history.append(result[0])
        return result

    @wraps(original_chunk)
    def plain(cache, bonus, requested, sampling, key, presence, eos):
        if not sampling.greedy:
            accepted = sum(history)
            if accepted >= 3 and max(history, default=0) >= 2:
                requested = min(requested, 8)
            elif accepted >= 2:
                requested = min(requested, 16)
        history.clear()
        return (yield from original_chunk(cache, bonus, requested, sampling, key, presence, eos))

    @wraps(original_stream)
    def stream(*args, **kwargs):
        history.clear()
        try:
            yield from original_stream(*args, **kwargs)
        finally:
            history.clear()

    generator._accept_sampling = accept
    generator._plain_chunk = plain
    generator._stream = stream
