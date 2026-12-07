"""Rank candidates without materializing a dense softmax output."""
from functools import lru_cache

import mlx.core as mx

from adapters.verify_stable_sampling import _SOURCE, _filter_weights


# The online sum and reductions follow MLX 0.32.4 softmax_looped.
# MIT License: Copyright © 2023 Apple Inc.
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


_METAL = r"""
const uint row = threadgroup_position_in_grid.x;
const uint thread_id = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
constexpr uint Width = 259840;
constexpr uint Threads = 1024;
constexpr uint PerThread = 4;
const device float* values = input + row*Width;
threadgroup float local_max[32], local_normalizer[32];
float maximum = -0x1.fffffep127f;
float normalizer = 0.0f;
for (uint i = thread_id*4; i < Width; i += Threads*PerThread) {
    float4 scores = *reinterpret_cast<const device float4*>(values + i);
    float chunk_max = -0x1.fffffep127f;
    for (int j = 0; j < 4; ++j) chunk_max = max(chunk_max, scores[j]);
    chunk_max = simd_max(chunk_max);
    if (lane == 0) peaks[row*2030 + i/128] = chunk_max;
    float previous = maximum;
    for (int j = 0; j < 4; ++j) maximum = maximum < scores[j] ? scores[j] : maximum;
    normalizer *= fast::exp(previous-maximum);
    for (int j = 0; j < 4; ++j) normalizer += fast::exp(scores[j]-maximum);
}
float previous = maximum;
maximum = simd_max(maximum);
normalizer *= fast::exp(previous-maximum);
normalizer = simd_sum(normalizer);
previous = maximum;
if (lane == 0) local_max[group] = maximum;
threadgroup_barrier(mem_flags::mem_threadgroup);
maximum = simd_max(local_max[lane]);
normalizer *= fast::exp(previous-maximum);
if (lane == 0) local_normalizer[group] = normalizer;
threadgroup_barrier(mem_flags::mem_threadgroup);
normalizer = simd_sum(local_normalizer[lane]);
normalizer = 1 / normalizer;
if (thread_id == 0) {
    stats[row*2] = maximum;
    stats[row*2+1] = normalizer;
}
"""


@lru_cache(maxsize=1)
def _stats_kernel():
    return mx.fast.metal_kernel(
        name="raon_softmax_stats_and_peaks", source=_METAL,
        input_names=["input"], output_names=["peaks", "stats"],
    )


@lru_cache(maxsize=3)
def _rank_kernel(chunk_pass, shards=1):
    return mx.fast.metal_kernel(
        name=f"raon_rank_sparse_softmax_{int(chunk_pass)}_{shards}", source=_SOURCE,
        header=(f"#define RAON_CHUNK_PASS {int(chunk_pass)}\n#define RAON_COMPACT_SOFTMAX 1\n"
                f"#define RAON_RANK_SHARDS {shards}\n"),
        input_names=["values", "stats"] if chunk_pass else ["values", "stats", "chunks"],
        output_names=["result"] if chunk_pass else ["result", "probabilities"],
    )


_MERGE = r"""
const uint row = threadgroup_position_in_grid.x;
const uint index = thread_position_in_threadgroup.x;
const uint shard = index / 64;
const device uint* row_ids = ids + row * Shards * 64;
const device float* row_weights = weights + row * Shards * 64;
const ulong key = rank_key(row_weights[index], row_ids[index]);
uint rank = index % 64;
for (uint other = 0; other < Shards; ++other) {
    if (other == shard) continue;
    uint lower = 0, upper = 64;
    while (lower < upper) {
        const uint mid = (lower + upper) / 2;
        const uint candidate = other * 64 + mid;
        if (rank_key(row_weights[candidate], row_ids[candidate]) > key) lower = mid + 1;
        else upper = mid;
    }
    rank += lower;
}
if (rank < 64) {
    result[row * 64 + rank] = row_ids[index];
    probabilities[row * 64 + rank] = row_weights[index];
}
"""


@lru_cache(maxsize=1)
def _merge_kernel():
    return mx.fast.metal_kernel(
        name="raon_merge_sampled_candidate_ranks", source=_MERGE,
        header=r"""
        inline ulong rank_key(float probability, uint token) {
            const uint bits = as_type<uint>(probability) & 0x7fffffffu;
            const uint weight_key = bits > 0x7f800000u ? 1u : bits + 2u;
            return (ulong(weight_key) << 18) | ulong(262143u - token);
        }""",
        input_names=["ids", "weights"], output_names=["result", "probabilities"],
    )


def ranked_candidates(logits, sampling):
    scores = logits.astype(mx.float32) / sampling.temperature
    rows = scores.shape[0]
    peaks, stats = _stats_kernel()(
        inputs=[scores], grid=(1024 * rows, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(rows, 2030), (rows, 2)], output_dtypes=[mx.float32, mx.float32],
    )
    chunks, = _rank_kernel(True)(
        inputs=[peaks, stats], template=[("Threads", 256)],
        grid=(256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, 64)], output_dtypes=[mx.uint32],
    )
    # Use more threadgroups for narrow batches without changing vocabulary tie order.
    shards = 4 if 2 <= rows <= 8 else 1
    threads = 1024 // shards
    ids, probabilities = _rank_kernel(False, shards)(
        inputs=[scores, stats, mx.sort(chunks, axis=-1)], template=[("Threads", threads)],
        grid=(1024, rows, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(rows, shards * 64), (rows, shards * 64)], output_dtypes=[mx.uint32, mx.float32],
    )
    if shards > 1:
        ids, probabilities = _merge_kernel()(
            inputs=[ids, probabilities], template=[("Shards", shards)],
            grid=(rows * shards * 64, 1, 1), threadgroup=(shards * 64, 1, 1),
            output_shapes=[(rows, 64), (rows, 64)], output_dtypes=[mx.uint32, mx.float32],
        )
    return ids, probabilities


def candidate_probabilities(logits, sampling):
    ids, probabilities = ranked_candidates(logits, sampling)
    return ids, _filter_weights(sampling.top_k, sampling.top_p)(probabilities)
