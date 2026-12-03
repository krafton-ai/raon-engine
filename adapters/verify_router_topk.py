"""Select six experts without sorting the whole router output."""
from functools import lru_cache

import mlx.core as mx


_LOCAL_SELECTION = r"""
const uint expert = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.x;
constexpr uint NoExpert = 0xffffffffu;
threadgroup float best_scores[24];
threadgroup uint best_experts[24];

float score = RANK_VALUE;
if (isnan(score)) score = INFINITY;
uint id = expert;
for (uint i = 0; i < 6; ++i) {
    const float next_score = simd_min(score);
    const uint next_id = simd_min(score == next_score ? id : NoExpert);
    if (lane == 0) {
        best_scores[group * 6 + i] = next_score;
        best_experts[group * 6 + i] = next_id;
    }
    if (id == next_id) {
        score = INFINITY;
        id = NoExpert;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (group != 0) return;
score = lane < 24 ? best_scores[lane] : INFINITY;
id = lane < 24 ? best_experts[lane] : NoExpert;
"""


_SOURCE = _LOCAL_SELECTION.replace("RANK_VALUE", "ranked[row * 128 + expert]") + r"""
for (uint i = 0; i < 6; ++i) {
    const float next_score = simd_min(score);
    const uint next_id = simd_min(score == next_score ? id : NoExpert);
    if (lane == 0) indices[row * 6 + i] = next_id;
    if (id == next_id) {
        score = INFINITY;
        id = NoExpert;
    }
}
"""


_CACHE_SOURCE = _LOCAL_SELECTION.replace("RANK_VALUE", "-(scores[row * 128 + expert] + bias[expert])") + r"""
threadgroup uint selected[6];
for (uint i = 0; i < 6; ++i) {
    const float next_score = simd_min(score);
    const uint next_id = simd_min(score == next_score ? id : NoExpert);
    if (lane == i) selected[i] = next_id;
    if (id == next_id) {
        score = INFINITY;
        id = NoExpert;
    }
}
simdgroup_barrier(mem_flags::mem_threadgroup);
const uint expert_id = lane < 6 ? selected[lane] : 0;
const uint slot = lane < 6 ? table[expert_id] : dummy;
const float raw = lane < 6 ? scores[row * 128 + expert_id] : 0.0f;
float total = 0.0f;
// Preserve the package's six-element reduction order, including zero-weight misses.
for (uint i = 0; i < 6; ++i) total += simd_shuffle(raw, i);
const float normalized = metal::precise::divide(raw, total + 1e-20f) * multiplier;
const float keep = slot != dummy ? normalized : 0.0f;
float sum = 0.0f, kept = 0.0f;
for (uint i = 0; i < 6; ++i) {
    sum += simd_shuffle(normalized, i);
    kept += simd_shuffle(keep, i);
}
if (lane < 6) {
    const uint out = row * 6 + lane;
    indices[out] = expert_id;
    slots[out] = slot;
    weights[out] = kept > 0.0f ? keep * metal::precise::divide(sum, max(kept, 1e-30f)) : 0.0f;
}
"""


@lru_cache(maxsize=2)
def _cache_kernel(activation_header):
    source = _CACHE_SOURCE
    values = "scores"
    if activation_header:
        values = "logits"
        source = source.replace(
            "float score = -(scores[row * 128 + expert] + bias[expert]);",
            """threadgroup float activated[128];
activated[expert] = raon_sigmoid(logits[row * 128 + expert]);
float score = -(activated[expert] + bias[expert]);""",
        ).replace("scores[row * 128 + expert_id]", "activated[expert_id]")
    return mx.fast.metal_kernel(
        name=f"raon_verify_router_cached_top6_{values}", source=source, header=activation_header or "",
        input_names=[values, "bias", "table", "dummy", "multiplier"],
        output_names=["indices", "slots", "weights"],
    )


def top_six_cached(values, bias, table, dummy, scale, *, activation_header=None):
    """Return expert IDs for cache accounting, plus slots and weights for the projections."""
    rows = values.size // 128
    shape = (*values.shape[:-1], 6)
    return _cache_kernel(activation_header)(
        inputs=[values, bias, table, dummy, scale],
        grid=(rows * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[shape] * 3, output_dtypes=[mx.uint32, mx.uint32, mx.float32],
    )
