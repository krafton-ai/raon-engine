"""Share BF16 MLA probabilities across value tiles in a single Metal dispatch."""
from functools import lru_cache
import mlx.core as mx

# The normalization follows the four values per lane and two levels of
# reduction in MLX 0.32.4's BF16 precise softmax (Apple Inc., MIT).
_SOURCE = r"""
constexpr uint Tiles = 2;
const uint qr = threadgroup_position_in_grid.z;
const uint ht = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const uint block = threadgroup_position_in_grid.x;
const uint heads = shape[0], length = shape[1];
const uint keys = dimensions[qr * 6 + 2];
const uint aligned = dimensions[qr * 6 + 4];
const uint stride = dimensions[qr * 6 + 5];
threadgroup bfloat16_t probabilities[8 * Chunks * 128];

const device bfloat16_t *src = inputs + (qr * heads + ht * 8 + simd) * length;
float scores[Chunks][4];
float mx = -INFINITY;
for (uint chunk = 0; chunk < Chunks; ++chunk) {
    const uint pos = chunk * 128 + lane * 4;
    for (uint j = 0; j < 4; ++j) {
        const float value = pos + j < length ? float(src[pos + j]) : -INFINITY;
        scores[chunk][j] = value;
        mx = metal::max(mx, value);
    }
}
mx = simd_max(mx);

float sums[Chunks];
for (uint chunk = 0; chunk < Chunks; ++chunk) {
    float segment = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        const float e = fast::exp(scores[chunk][j] - mx);
        scores[chunk][j] = e;
        segment += e;
    }
    sums[chunk] = simd_sum(segment);
}
const float inv = 1.0f / simd_sum(lane < Chunks ? sums[lane] : 0.0f);
for (uint chunk = 0; chunk < Chunks; ++chunk) {
    const uint base = (simd * Chunks + chunk) * 128 + lane * 4;
    for (uint j = 0; j < 4; ++j) {
        probabilities[base + j] = bfloat16_t(scores[chunk][j] * inv);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const short2 frag = raon_frag_coord(lane);
const uint head = ht * 8 + frag.y;
const uint first_col = ((block * 8 + simd) * Tiles) * 8 + frag.x;
simdgroup_matrix<float, 8, 8> result[Tiles];
for (uint n = 0; n < Tiles; ++n) result[n] = simdgroup_matrix<float,8,8>(0.0f);
const uint tail = aligned < keys ? stride : 0;
const uint p_offset = frag.y * Chunks * 128;
for (uint pos = 0; pos < aligned + tail; pos += 8) {
    // The regular MLX GEMM accumulates its padded tail before the full tiles.
    const uint k = pos < tail ? aligned + pos : pos - tail;
    const uint k0 = k + frag.x, k1 = k0 + 1;
    const uint kv = k + frag.y;
    simdgroup_matrix<float, 8, 8> a;
    a.thread_elements()[0] = k0 >= keys ? 0.0f :
        float(probabilities[p_offset + k0]);
    a.thread_elements()[1] = k1 >= keys ? 0.0f :
        float(probabilities[p_offset + k1]);
    for (uint n = 0; n < Tiles; ++n) {
        const uint n0 = first_col + n * 8;
        simdgroup_matrix<float, 8, 8> b;
        b.thread_elements()[0] = kv < keys ? float(latent[kv * 512 + n0]) : 0.0f;
        b.thread_elements()[1] = kv < keys ? float(latent[kv * 512 + n0 + 1]) : 0.0f;
        simdgroup_multiply_accumulate(result[n], a, b, result[n]);
    }
}
const uint start = (qr * heads + head) * 512 + first_col;
for (uint n = 0; n < Tiles; ++n) {
    out[start + n * 8] = bfloat16_t(result[n].thread_elements()[0]);
    out[start + n * 8 + 1] = bfloat16_t(result[n].thread_elements()[1]);
}
"""


@lru_cache(maxsize=1)
def _kernel(header):
    return mx.fast.metal_kernel(
        name="raon_mla_tiled_probability_value", source=_SOURCE, header=header,
        input_names=["inputs", "latent", "dimensions", "shape"], output_names=["out"],
    )


def fused_value(package, inputs, latent, plans):
    rows, heads, length = inputs.shape
    _, dims, shape = plans
    out, = _kernel(package["_MMA_HEADER"])(
        inputs=[inputs, latent, dims, shape],
        template=[("Chunks", (length + 127) // 128)],
        grid=(1024, heads // 8, rows), threadgroup=(256, 1, 1),
        output_shapes=[(rows, heads, 512)], output_dtypes=[mx.bfloat16],
    )
    return out
