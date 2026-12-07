"""Overlap the first DFlash2 context projection with long greedy verification."""
from functools import wraps

import mlx.core as mx

from adapters.draft_prefill import _project_initial_kv


def use_greedy_context_overlap(generator, *, prefill_package=None):
    draft = generator.draft
    fc = draft.q.get("fc.weight")
    if (draft.window != 2048 or draft.L != 5 or fc is None
            or fc[2].get("mode") != "nvfp4" or fc[0].shape != (2560, 6400)):
        return
    request = generator._stream
    accept = generator._accept_greedy
    add_context = draft.add_context
    active = False
    pending = None
    context_stream = None

    def append(buffer, rows):
        if buffer is None:
            return rows
        return mx.concatenate((buffer, rows), axis=2)[:, :, -draft.window:]

    @wraps(add_context)
    def add(features):
        nonlocal pending
        saved, pending = pending, None
        count = len(features)
        # The one-row matmul uses a different reduction order.
        if saved is None or not 2 <= count <= len(saved[1]) or draft.ctx_pos != saved[0]:
            return add_context(features)
        offset, normalized = saved
        keys, values = zip(*_project_initial_kv(draft, normalized[:count], offset), strict=True)
        draft.set_state(([append(cache, key) for cache, key in zip(draft.k_ctx, keys, strict=True)],
                         [append(cache, val) for cache, val in zip(draft.v_ctx, values, strict=True)],
                         offset + count))

    @wraps(accept)
    def greedy(logits, proposal, tokens, features, *rest):
        nonlocal pending, context_stream
        pending = None
        if (active and features.dtype == mx.bfloat16
                and 6 <= len(features) <= 8 and features.shape[1] == 51200):
            if context_stream is None:
                context_stream = mx.new_stream(mx.gpu)
            mx.async_eval(logits)
            with mx.stream(context_stream):
                normalized = mx.fast.rms_norm(
                    draft.mm(features, "fc.weight"), draft.W("hidden_norm.weight"), draft.eps,
                )
                mx.async_eval(normalized)
            pending = draft.ctx_pos, normalized
        return accept(logits, proposal, tokens, features, *rest)

    @wraps(request)
    def run(ids, max_tokens, eos, sampling, effort=None):
        nonlocal active, pending
        active = len(ids) > draft.window and (sampling is None or sampling.greedy)
        cache_limit = generator.CACHE_LIMIT
        prefill_limit = None
        if active:
            if prefill_package is not None:
                prefill_limit = prefill_package.get("_PREFILL_CACHE_LIMIT")
                if prefill_limit is not None:
                    prefill_package["_PREFILL_CACHE_LIMIT"] = min(prefill_limit, 62_500_000)
            # Bound inactive MLX buffers during long greedy decoding.
            generator.CACHE_LIMIT = min(cache_limit, 384 << 20)
        try:
            yield from request(ids, max_tokens, eos, sampling, effort)
        finally:
            if prefill_limit is not None:
                prefill_package["_PREFILL_CACHE_LIMIT"] = prefill_limit
            if generator.CACHE_LIMIT != cache_limit:
                generator.CACHE_LIMIT = cache_limit
                mx.set_cache_limit(cache_limit)
            active = False
            pending = None

    draft.add_context = add
    generator._accept_greedy = greedy
    generator._stream = run
