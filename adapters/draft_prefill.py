"""Keep only the prompt activations the DFlash2 context can attend to."""

from functools import wraps
from types import FunctionType

import mlx.core as mx


def use_trimmed_draft_prefill(generator, package, *, project_context=False):
    """Trim captured prompt taps and optionally overlap the initial draft projection."""
    prefill = generator._prefill
    function = getattr(prefill, "__func__", None)
    state = package.get("_STATE")
    if (function is None or function.__globals__ is not package or "_pop_taps" not in function.__code__.co_names
            or state is None or not callable(package.get("_pop_taps"))
            or generator.PREFILL_CHUNK != generator.draft.window):
        return

    @wraps(prefill)
    def trimmed(ids, cache):
        width = generator.draft.window
        skip = (len(ids) - width) % width
        if len(ids) <= width or skip == 0:
            return prefill(ids, cache)

        pop = package["_pop_taps"]

        def capture():
            nonlocal skip
            if skip == 0:
                return pop()
            discard, skip = skip, 0
            taps = state.taps
            if not taps or any(rows.shape[1] <= discard for _, rows in taps):
                return pop()
            taps = sorted(taps, key=lambda tap: tap[0])
            state.taps = []
            return mx.concatenate(
                [rows[0, discard:].reshape(rows.shape[1] - discard, -1) for _, rows in taps], axis=-1,
            )

        # Keep the package's prefill and its cache policy, with a request-local capture hook.
        scoped = FunctionType(function.__code__, {**package, "_pop_taps": capture},
                              function.__name__, function.__defaults__, function.__closure__)
        return scoped(generator, ids, cache)

    generator._prefill = trimmed
    draft = generator.draft
    fc = draft.q.get("fc.weight")
    if (project_context and draft.window == 2048 and draft.L == 5 and fc is not None
            and fc[2].get("mode") == "nvfp4" and fc[0].shape == (2560, 6400)):
        _overlap_prefill_context(generator, package, function)


def _project_initial_kv(draft, normalized, offset):
    width = normalized.shape[0]
    shape = (1, width, draft.nkv, draft.hd)
    projected = []
    for i in range(draft.L):
        prefix = f"layers.{i}.self_attn."
        key = draft.mm(normalized, prefix + "k_proj.weight").reshape(shape)
        value = draft.mm(normalized, prefix + "v_proj.weight").reshape(shape)
        key = mx.fast.rms_norm(key, draft.W(prefix + "k_norm.weight"), draft.eps).transpose(0, 2, 1, 3)
        projected.append((draft._rope(key, offset), value.transpose(0, 2, 1, 3)))
    return projected


def _overlap_prefill_context(generator, package, function):
    """Build the initial draft context while the target finishes the prompt."""
    prefill = generator._prefill
    draft = generator.draft
    add = draft.add_context
    state, pop = package["_STATE"], package["_pop_taps"]
    stream = None
    prepared = None

    @wraps(prefill)
    def project(ids, cache):
        nonlocal stream, prepared
        prepared = None
        window = draft.window
        offset = len(ids) - window
        # Only the final two prompt chunks overlap the draft window.
        first = ((len(ids) - 2) // window) * window - offset
        left = first // 32 * 32
        middle_start = (first + 31) // 32 * 32
        bridge = middle_start - left
        # Keep the boundary projection on the same tiled matmul as the full window.
        min_tile_rows = 320
        middle_end = window - min_tile_rows + bridge
        if offset <= 0 or left < min_tile_rows or middle_end - middle_start < min_tile_rows:
            return prefill(ids, cache)

        if stream is None:
            stream = mx.new_stream(mx.gpu)
        edges, projected = [], []
        context = None

        def capture():
            nonlocal context
            if len(projected) == 2:
                last = pop()
                with mx.stream(stream):
                    boundary = draft.mm(mx.concatenate((*edges, last), axis=0), "fc.weight")
                    left_rows, middle_rows = projected
                    whole = mx.concatenate(
                        (left_rows, boundary[:bridge], middle_rows, boundary[bridge:]), axis=0,
                    )
                    # The projection tiles are independent. Key and value matmuls need the original
                    # window shape to keep the same BF16 reduction and rounding as add_context.
                    hidden = mx.fast.rms_norm(whole, draft.W("hidden_norm.weight"), draft.eps)
                    keys, values = zip(*_project_initial_kv(draft, hidden, offset), strict=True)
                    context = (list(keys), list(values), offset + window)
                    mx.async_eval(keys, values)
                return last

            taps = sorted(state.taps, key=lambda x: x[0])
            state.taps = []
            count = taps[0][1].shape[1]

            def pack(start, end):
                return mx.concatenate(
                    [rows[0, start:end].reshape(end - start, -1) for _, rows in taps], axis=-1,
                )

            if not projected:
                start, end = count - first, count - first + left
                carry = pack(end, count) if end < count else None
            else:
                start, end = middle_start - first, middle_end - first
                carry = pack(end, count)
                if start:
                    carry = mx.concatenate((pack(0, start), carry), axis=0)
            body = pack(start, end)
            with mx.stream(stream):
                activation = draft.mm(body, "fc.weight")
                projected.append(activation)
                mx.async_eval(activation)
            if carry is not None:
                edges.append(carry)
                return carry
            return body[:0]

        scoped = FunctionType(function.__code__, {**package, "_pop_taps": capture},
                              function.__name__, function.__defaults__, function.__closure__)
        logits, carry, _ = scoped(generator, ids, cache)
        prepared = carry, context
        return logits, carry, offset

    @wraps(add)
    def append(features):
        nonlocal prepared
        initial, prepared = prepared, None
        if initial is None or features is not initial[0]:
            return add(features)
        draft.set_state(initial[1])

    generator._prefill = project
    draft.add_context = append
