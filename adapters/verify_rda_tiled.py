"""Reuse one query, key and decay load across two RDA value rows."""
from functools import lru_cache

import mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_kernel


# Adapted from the vector gate kernel in MLX LM (Copyright © 2025 Apple Inc.).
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


_SOURCE = r"""
constexpr uint ValuesPerLane = 4;
const uint lane = thread_position_in_threadgroup.x;
const uint head = thread_position_in_grid.z;
const uint key_head = head / (ValueHeads / KeyHeads);
const uint first_value = thread_position_in_grid.y * Tile;
const uint first_key = lane * ValuesPerLane;
float state[Tile][ValuesPerLane];
for (uint row = 0; row < Tile; ++row) {
    const uint offset = (head * Values + first_value + row) * 128 + first_key;
    for (uint j = 0; j < ValuesPerLane; ++j) state[row][j] = state_in[offset + j];
}
for (uint t = 0; t < Steps; ++t) {
    const uint qo = (t * KeyHeads + key_head) * 128 + first_key;
    const uint go = (t * ValueHeads + head) * 128 + first_key;
    const uint vo = (t * ValueHeads + head) * Values + first_value;
    float query[ValuesPerLane], key[ValuesPerLane], decay[ValuesPerLane];
    for (uint j = 0; j < ValuesPerLane; ++j) {
        query[j] = q[qo + j];
        key[j] = k[qo + j];
        decay[j] = g[go + j];
    }
    for (uint row = 0; row < Tile; ++row) {
        float memory = 0.0f;
        for (uint j = 0; j < ValuesPerLane; ++j) {
            state[row][j] = state[row][j] * decay[j];
            memory += state[row][j] * key[j];
        }
        memory = simd_sum(memory);
        const float delta = (v[vo + row] - memory) * beta[t * ValueHeads + head];
        float out = 0.0f;
        for (uint j = 0; j < ValuesPerLane; ++j) {
            state[row][j] = state[row][j] + key[j] * delta;
            out += state[row][j] * query[j];
        }
        out = simd_sum(out);
        if (lane == 0) y[vo + row] = static_cast<bfloat16_t>(out);
    }
}
for (uint row = 0; row < Tile; ++row) {
    const uint offset = (head * Values + first_value + row) * 128 + first_key;
    for (uint j = 0; j < ValuesPerLane; ++j) state_out[offset + j] = state[row][j];
}
"""


_PACKED_SOURCE = _SOURCE.replace(
    "float state[Tile][ValuesPerLane];", "float4 state[Tile];",
).replace(
    "for (uint j = 0; j < ValuesPerLane; ++j) state[row][j] = state_in[offset + j];",
    "state[row] = reinterpret_cast<device const float4*>(state_in)[offset / 4];",
).replace(
    "for (uint j = 0; j < ValuesPerLane; ++j) state_out[offset + j] = state[row][j];",
    "reinterpret_cast<device float4*>(state_out)[offset / 4] = state[row];",
).replace(
    """float query[ValuesPerLane], key[ValuesPerLane], decay[ValuesPerLane];
    for (uint j = 0; j < ValuesPerLane; ++j) {
        query[j] = q[qo + j];
        key[j] = k[qo + j];
        decay[j] = g[go + j];
    }""",
    """const float4 query = float4(reinterpret_cast<device const vec<bfloat16_t, 4>*>(q)[qo / 4]);
    const float4 key = float4(reinterpret_cast<device const vec<bfloat16_t, 4>*>(k)[qo / 4]);
    const float4 decay = reinterpret_cast<device const float4*>(g)[go / 4];""",
)


@lru_cache(maxsize=2)
def _kernel(packed):
    return mx.fast.metal_kernel(
        name="raon_verify_rda_packed" if packed else "raon_verify_rda_tiled", input_names=["q", "k", "v", "g", "beta", "state_in"],
        output_names=["y", "state_out"], source=_PACKED_SOURCE if packed else _SOURCE,
    )


def tiled_update(q, k, v, g, beta, state, tile=2, *, packed=False):
    _, steps, key_heads, _ = k.shape
    value_heads, values = v.shape[2:]
    return _kernel(packed)(
        inputs=[q, k, v, g, beta, state],
        template=[("Tile", tile), ("Steps", steps), ("KeyHeads", key_heads),
                  ("ValueHeads", value_heads), ("Values", values)],
        grid=(32, values // tile, value_heads), threadgroup=(32, 4, 1),
        output_shapes=[v.shape, state.shape], output_dtypes=[q.dtype, state.dtype],
    )


def use_tiled_verify_rda(generator, package, *, packed=False):
    """Batch verification only. Keep the original kernel for ordinary decode and rollback."""
    verify = generator._verify
    original = package["gated_delta_kernel"]

    name = "verify_rda_vector_current" if packed else "verify_rda_tiled"

    def update(q, k, v, g, beta, state, mask=None):
        if (mask is not None or q.shape[0] != 1 or not 2 <= q.shape[1] <= 8 or q.shape[-1] != 128
                or v.shape[-1] % 8 or g.ndim != 4 or g.dtype != mx.float32
                or any(x.dtype != mx.bfloat16 for x in (q, k, v, beta)) or state.dtype != mx.float32
                or (packed and (q.shape[1] > 6 or q.shape[2:] != (40, 128) or v.shape != q.shape))
                or not package["_exact_enabled"]()):
            return original(q, k, v, g, beta, state, mask)
        package["_STATE"].replays.append((q, k, v, g, beta, state))
        signature = (q.shape[1], q.shape[2], v.shape[2], v.shape[-1])
        return package["_verify_kernel_try"](
            name, signature, lambda: tiled_update(q, k, v, g, beta, state, packed=packed),
            lambda: gated_delta_kernel(q, k, v, g, beta, state),
        )

    def verify_tiled(*args, **kwargs):
        package["gated_delta_kernel"] = update
        try:
            return verify(*args, **kwargs)
        finally:
            package["gated_delta_kernel"] = original

    generator._verify = verify_tiled
