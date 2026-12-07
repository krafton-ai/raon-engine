"""Rank bounded fallback samples without materializing dense softmax probabilities."""

from functools import lru_cache

import mlx.core as mx

from adapters.verify_sparse_softmax import _METAL
from adapters.verify_stable_sampling import _SOURCE, _filter_weights


_SORT_HINT = r"""
threadgroup ulong ranked[Count];
if (thread_id < Count) {
    const uint token = ids[thread_id];
    const float probability = fast::exp(values[token] - maximum) * normalizer;
    ranked[thread_id] = (ulong(as_type<uint>(probability)) << 18) | (262143u - token);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint span = 2; span <= Count; span *= 2) {
    for (uint stride = span / 2; stride; stride /= 2) {
        const uint peer = thread_id ^ stride;
        if (thread_id < Count && thread_id < peer) {
            const ulong first = ranked[thread_id], second = ranked[peer];
            if ((first < second) == ((thread_id & span) == 0u)) {
                ranked[thread_id] = second;
                ranked[peer] = first;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
if (thread_id < 64) {
    ordered[thread_id] = 262143u - uint(ranked[thread_id] & 262143u);
    selected[thread_id] = as_type<float>(uint(ranked[thread_id] >> 18));
}
if (thread_id == 0) {
    const float best = as_type<float>(uint(ranked[0] >> 18));
    const float kth = as_type<float>(uint(ranked[TopK - 1] >> 18));
    const float bound = Tail ? as_type<float>(uint(ranked[63] >> 18)) : 0.0f;
    certified[0] = isfinite(best) && isfinite(kth) && kth > bound;
}
"""


@lru_cache(maxsize=1)
def _score_hint():
    return mx.fast.metal_kernel(
        name="raon_fallback_softmax_and_head_hint", source=_METAL + _SORT_HINT,
        input_names=["input", "ids"], output_names=["peaks", "stats", "ordered", "selected", "certified"],
    )


@lru_cache(maxsize=2)
def _rank(chunk_pass):
    if chunk_pass:
        inputs = ["values", "stats", "certified"]
        outputs = ["result"]
        guard = """if (certified[0]) {
    const uint tid = thread_position_in_threadgroup.x;
    if (tid < 64) result[tid] = 0;
    return;
}
"""
    else:
        inputs = ["values", "stats", "chunks", "certified", "ordered", "selected"]
        outputs = ["result", "probabilities"]
        guard = """if (certified[0]) {
    const uint tid = thread_position_in_threadgroup.x;
    if (tid < 64) {
        result[tid] = ordered[tid];
        probabilities[tid] = selected[tid];
    }
    return;
}
"""
    return mx.fast.metal_kernel(
        name=f"raon_fallback_sparse_or_hint_{int(chunk_pass)}",
        source=guard + _SOURCE,
        header=f"#define RAON_CHUNK_PASS {int(chunk_pass)}\n#define RAON_COMPACT_SOFTMAX 1\n",
        input_names=inputs, output_names=outputs,
    )


def candidates(logits, params, hint, *, tail):
    scores = logits[None].astype(mx.float32) / params.temperature
    peaks, stats, ordered, selected, certified = _score_hint()(
        inputs=[scores, hint], template=[("Count", hint.size), ("TopK", params.top_k), ("Tail", tail)],
        grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(1, 2030), (1, 2), (64,), (64,), (1,)],
        output_dtypes=[mx.float32, mx.float32, mx.uint32, mx.float32, mx.bool_],
    )
    chunks, = _rank(True)(
        inputs=[peaks, stats, certified], template=[("Threads", 256)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, 64)], output_dtypes=[mx.uint32],
    )
    ids, probabilities = _rank(False)(
        inputs=[scores, stats, mx.sort(chunks, axis=-1), certified, ordered, selected],
        template=[("Threads", 1024)], grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(1, 64), (1, 64)], output_dtypes=[mx.uint32, mx.float32],
    )
    return ids, _filter_weights(params.top_k, params.top_p)(probabilities), certified
