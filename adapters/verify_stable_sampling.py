"""Rank exact float32 target probabilities, preserving vocabulary tie order."""
from functools import lru_cache
from types import FunctionType, MethodType

import mlx.core as mx


_SOURCE = r"""
#ifndef RAON_RANK_SHARDS
#define RAON_RANK_SHARDS 1
#endif
constexpr uint Pool = RAON_CHUNK_PASS ? 1024 : 16384 / RAON_RANK_SHARDS;
constexpr uint Per = Pool / Threads, NSG = Threads / 32;
const uint row=threadgroup_position_in_grid.y;
const uint shard = threadgroup_position_in_grid.x;
const uint t=thread_position_in_threadgroup.x;
const uint lane=thread_index_in_simdgroup;
const uint sg=simdgroup_index_in_threadgroup;
const uint base=t*Per;
#if RAON_COMPACT_SOFTMAX
const device float* data = values + row * (RAON_CHUNK_PASS ? 2030 : 259840);
const float max_score = stats[row * 2], inverse = stats[row * 2 + 1];
#else
const device float* data = values + row * (RAON_CHUNK_PASS ? 1015 : 259840);
#endif
uint key[Per];
for (uint i = 0; i < Per; ++i) {
    const uint pos = base + i;
    uint bits;
#if RAON_CHUNK_PASS
    if (pos >= 1015) {
        key[i] = 0;
        continue;
    }
#if RAON_COMPACT_SOFTMAX
    bits = as_type<uint>(fast::exp(max(data[2 * pos], data[2 * pos + 1]) - max_score) * inverse);
#else
    bits = as_type<uint>(data[pos]);
#endif
#else
    const uint global_pos = pos + shard * Pool;
    const uint token = chunks[row * 64 + global_pos / 256] * 256 + global_pos % 256;
#if RAON_COMPACT_SOFTMAX
    bits = as_type<uint>(fast::exp(data[token] - max_score) * inverse);
#else
    bits = as_type<uint>(data[token]);
#endif
#endif
    // Softmax yields nonnegative values. Reserve zero for the padded chunks.
    key[i] = (bits & 0x7fffffffu) > 0x7f800000u ? 1u : (bits & 0x7fffffffu) + 2u;
}
threadgroup uint bucket[NSG*16];
threadgroup uint totals[16];
threadgroup uint prefix;
threadgroup uint rank;
if (t==0) { prefix=0; rank=64; }
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int shift=28;shift>=0;shift-=4) {
    const uint prev=prefix;
    // A lane processes at most 16 entries, so the byte counters cannot overflow.
    uint4 packed=uint4(0);
    for (uint i=0;i<Per;++i) {
        if (shift==28 || (key[i]>>(shift+4))==(prev>>(shift+4))) {
            uint b=(key[i]>>shift)&15u;
            packed[b>>2]+=1u<<((b&3u)*8);
        }
    }
    for (uint i=0;i<16;++i) {
        const uint count=simd_sum((packed[i>>2]>>((i&3u)*8))&255u);
        if (lane==0) bucket[i*NSG+sg]=count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<16) {
        uint count=0;
        for (uint j=0;j<NSG;++j) count+=bucket[t*NSG+j];
        totals[t]=count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t==0) {
        uint wanted=rank;
        for (int j=15;j>=0;--j) {
            if (totals[j]>=wanted) {
                prefix=prev|(uint(j)<<shift);
                rank=wanted;
                break;
            }
            wanted-=totals[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
uint gt=0, same=0;
for (uint i=0;i<Per;++i) {
    gt+=(key[i]>prefix);
    same+=(key[i]==prefix);
}
uint top_count=simd_sum(gt);
uint equal_count=simd_sum(same);
uint start_top=simd_prefix_exclusive_sum(gt);
uint start_eq=simd_prefix_exclusive_sum(same);
if (lane==0) { bucket[sg]=top_count; bucket[NSG+sg]=equal_count; }
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint j=0;j<NSG;++j) {
    if (j<sg) start_top+=bucket[j];
    start_eq+=bucket[j];
    if (j<sg) start_eq+=bucket[NSG+j];
}
threadgroup ulong order[64];
for (uint i=0;i<Per;++i) {
    uint pos=base+i;
    // Break score ties by the original position in the input pool.
    ulong record=(ulong(key[i])<<14)|(16383u-pos);
    if (key[i]>prefix) order[start_top++]=record;
    else if (key[i]==prefix && start_eq<64) order[start_eq++]=record;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint size=2;size<=64;size*=2) {
    for (uint stride=size/2;stride;stride/=2) {
        uint peer=t^stride;
        if (t<64 && t<peer) {
            ulong a=order[t], b=order[peer];
            bool descend=(t&size)==0;
            if ((a<b)==descend) { order[t]=b; order[peer]=a; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
if (t<64) {
    uint original=16383u-(order[t]&16383u);
#if RAON_CHUNK_PASS
    result[row * 64 + t] = original;
#else
    const uint global_pos = original + shard * Pool;
    const uint token = chunks[row * 64 + global_pos / 256] * 256 + global_pos % 256;
    const uint out = (row * RAON_RANK_SHARDS + shard) * 64 + t;
    result[out] = token;
#if RAON_COMPACT_SOFTMAX
    probabilities[out] = fast::exp(data[token] - max_score) * inverse;
#endif
#endif
}
"""


@lru_cache(maxsize=2)
def _kernel(chunk_pass):
    return mx.fast.metal_kernel(
        name=f"raon_verify_probability_radix_{int(chunk_pass)}", source=_SOURCE,
        header=f"#define RAON_CHUNK_PASS {int(chunk_pass)}\n#define RAON_COMPACT_SOFTMAX 0\n",
        input_names=["values"] if chunk_pass else ["values", "chunks"], output_names=["result"],
    )


def _candidate_ids(probabilities):
    """Find exact top probabilities with ties broken by vocabulary position."""
    rows = probabilities.shape[0]
    peaks = probabilities.reshape(rows, 1015, 256).max(axis=-1)
    chunks, = _kernel(True)(
        inputs=[peaks], template=[("Threads", 256)],
        grid=(256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, 64)], output_dtypes=[mx.uint32],
    )
    chunks = mx.sort(chunks, axis=-1)
    indices, = _kernel(False)(
        inputs=[probabilities, chunks], template=[("Threads", 1024)],
        grid=(1024, rows, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(rows, 64)], output_dtypes=[mx.uint32],
    )
    return indices


@lru_cache(maxsize=12)
def _filter_weights(top_k, top_p):
    @mx.compile
    def filter_weights(values):
        kth = values[..., top_k - 1:top_k]
        values = mx.where(values >= kth, values, 0.0)
        if top_p < 1.0:
            cumulative = mx.cumsum(values, axis=-1)
            total = mx.sum(values, axis=-1, keepdims=True)
            keep = mx.sum(cumulative - values < top_p * total, axis=-1, keepdims=True)
            threshold = mx.take_along_axis(values, keep - 1, axis=-1)
            values = mx.where(values >= threshold, values, 0.0)
        return values / mx.sum(values, axis=-1, keepdims=True)

    return filter_weights


def _candidate_probabilities(logits, sampling):
    probabilities = mx.softmax(logits.astype(mx.float32) / sampling.temperature, axis=-1)
    ids = _candidate_ids(probabilities)
    values = mx.take_along_axis(probabilities, ids, axis=-1)
    return ids, _filter_weights(sampling.top_k, sampling.top_p)(values)


def use_stable_verify_sampling(generator, package):
    """Select the package's same top-k probabilities over fewer vocabulary blocks."""
    accept = generator._accept_sampling
    original = getattr(accept, "__func__", None)
    fallback = package.get("_candidates")
    try_kernel = package.get("_verify_kernel_try")
    if original is None or fallback is None or try_kernel is None or package.get("_CANDIDATES") != 64:
        return

    from adapters import verify_draw, verify_sparse_softmax

    def candidates(logits, sampling):
        if (logits.ndim != 2 or logits.shape[-1] != 259840 or not 2 <= logits.shape[0] <= 24
                or not 0 < sampling.top_k <= 64):
            return fallback(logits, sampling)
        def dense_candidates():
            return try_kernel(
                "verify_fp32_stable_sampling", logits.shape,
                lambda: _candidate_probabilities(logits, sampling),
                lambda: fallback(logits, sampling),
            )

        return try_kernel(
            "verify_compact_softmax", logits.shape,
            lambda: verify_sparse_softmax.candidate_probabilities(logits, sampling),
            dense_candidates,
        )

    namespace = dict(original.__globals__, _candidates=candidates)
    replacement = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    replacement.__kwdefaults__ = original.__kwdefaults__
    reference = MethodType(replacement, generator)

    def accept_bounded(logits, prop, toks, feats, sp, key, pos, ema, rounds):
        rows = len(prop) + 1
        # The package's overlap path also prepares the next draft context.
        if (not generator.overlap and 2 <= rows <= 24 and 0 < sp.top_k <= 64
                and logits.shape[-1] == 259840 and key.shape == (2,) and key.dtype == mx.uint32):
            if mx.__version__ == "0.32.4" and 0 < sp.top_p <= 1:
                ranked = try_kernel(
                    "verify_raw_ranked_probabilities", (rows, logits.shape[-1]),
                    lambda: verify_sparse_softmax.ranked_candidates(logits[:rows], sp),
                    lambda: None,
                )
                if ranked is not None and ranked[0].shape == (rows, 64):
                    result = try_kernel(
                        "verify_native_filter_and_draw", (rows, sp.top_k, sp.top_p < 1),
                        lambda: verify_draw.filtered_draw(
                            *ranked, mx.array(prop, mx.uint32), key, sp.top_k, sp.top_p,
                        ),
                        lambda: None,
                    )
                    if result is not None:
                        kept, token, _, _ = result.tolist()
                        return kept, token, None, result[2:]
            ids, weights = candidates(logits[:rows].astype(mx.float32), sp)
            if ids is not None and ids.shape == (rows, 64):
                result = try_kernel(
                    "verify_fused_sampled_draw", rows,
                    lambda: verify_draw.draw(ids, weights, mx.array(prop, mx.uint32), key),
                    lambda: None,
                )
                if result is not None:
                    accepted, token, _, _ = result.tolist()
                    return accepted, token, None, result[2:]
        return reference(logits, prop, toks, feats, sp, key, pos, ema, rounds)

    generator._accept_sampling = accept_bounded


def stable_plain_chunk(chunk, package, take_hint):
    """Keep the one-token sampler's RNG and replace only its bounded candidate search."""
    original = getattr(chunk, "__func__", None)
    one_row = package.get("_sample_row")
    try_kernel = package.get("_verify_kernel_try")
    if (original is None or one_row is None or try_kernel is None or
            package.get("_CANDIDATES") != 64 or mx.__version__ != "0.32.4"):
        return chunk

    from adapters import fallback_head_sampling

    def sample(logits, sampling, key):
        hint = take_hint()
        if logits.shape != (259840,) or not 0 < sampling.top_k <= 64:
            return one_row(logits, sampling, key)

        def rank():
            if hint is not None:
                ids, tail = hint
                indices, probabilities, _ = fallback_head_sampling.candidates(logits, sampling, ids, tail=tail)
            else:
                indices, probabilities = _candidate_probabilities(logits[None], sampling)
            j = mx.random.categorical(mx.log(probabilities[0]), key=key)
            return indices[0][j]

        head_shape = None if hint is None else (hint[0].size, hint[1])
        return try_kernel("single_fp32_stable_sampling", (sampling.top_k, head_shape), rank,
                          lambda: one_row(logits, sampling, key))

    namespace = dict(original.__globals__, _sample_row=sample)
    replacement = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    replacement.__kwdefaults__ = original.__kwdefaults__
    return MethodType(replacement, chunk.__self__)
