"""Sample DFlash2 acceptance and rollback corrections with MLX's RNG sequence."""
from functools import lru_cache

import mlx.core as mx

# Threefry counter mapping follows MLX 0.32.4 random.metal (Apple Inc., MIT).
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


_HEADER = r"""
inline uint2 raon_threefry(uint2 key, uint2 counters) {
    constexpr uint rotations[2][4] = {{13,15,26,6},{17,29,16,24}};
    const uint parity = key.x ^ key.y ^ 0x1BD11BDAu;
    const uint schedule[3] = {key.x, key.y, parity};
    uint2 v = counters + key;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint r = rotations[k%2][j];
            v.x += v.y;
            v.y = ((v.y << r) | (v.y >> (32-r))) ^ v.x;
        }
        v.x += schedule[(k+1)%3];
        v.y += schedule[(k+2)%3] + k+1;
    }
    return v;
}

inline float raon_uniform(uint2 key, uint index, uint count) {
    const uint half_size = (count+1)/2;
    if (index < half_size) {
        const uint second = ((count & 1u) && index==half_size-1) ? 0 : index+half_size;
        return min(float(raon_threefry(key,uint2(index,second)).x) * 0x1.0p-32f, 0x1.fffffep-1f);
    }
    return min(float(raon_threefry(key,uint2(index-half_size,index)).y) * 0x1.0p-32f, 0x1.fffffep-1f);
}

inline float raon_score(float weight, uint2 key, uint index, uint count) {
    const float uniform = raon_uniform(key,index,count);
    const float gumbel = -metal::precise::log(-metal::precise::log(uniform));
    return gumbel + metal::precise::log(weight);
}
"""

_SOURCE = r"""
const uint draw = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint row = simdgroup_index_in_threadgroup;
threadgroup uint2 split[3];
threadgroup uint accepted[Rows];
threadgroup uint correction[Rows];

if (tid<3) split[tid] = raon_threefry(uint2(keys[draw*2],keys[draw*2+1]),uint2(tid,tid+3));
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint2 accept_key(split[2].x,split[0].y), sample_key(split[1].y,split[2].y);
const uint a = 64*row + lane, b = a+32;
const uint proposal = row+1 < Rows ? proposals[draw*(Rows-1)+row] : 0xffffffffu;
const float pa = weights[a], pb = weights[b];
const bool match_a = ids[a]==proposal, match_b = ids[b]==proposal;
const float proposal_probability = simd_sum((match_a ? pa : 0.f) + (match_b ? pb : 0.f));
const float score_a = raon_score(match_a ? 0.f : pa,sample_key,a,Rows*64);
const float score_b = raon_score(match_b ? 0.f : pb,sample_key,b,Rows*64);
const bool nan_a = isnan(score_a), nan_b = isnan(score_b);
const bool choose_b = (nan_b && !nan_a) || (!nan_a && !nan_b && score_b>score_a);
const float score = choose_b ? score_b : score_a;
const uint rank = choose_b ? lane+32 : lane;
const bool some_nan = simd_any(isnan(score));
const float max_score = simd_max(isnan(score) ? -INFINITY : score);
const bool winner = some_nan ? isnan(score) : score==max_score;
const uint chosen_rank = simd_min(winner ? rank : 64u);
if (lane==0) {
    accepted[row] = row+1==Rows || raon_uniform(accept_key,row,Rows-1)<proposal_probability;
    correction[row] = ids[row*64+chosen_rank];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid==0) {
    uint keep=0;
    while (keep+1<Rows && accepted[keep]) ++keep;
    result[4*draw] = keep;
    result[4*draw+1] = correction[keep];
    result[4*draw+2] = split[0].x;
    result[4*draw+3] = split[1].x;
}
"""

@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="raon_exact_bounded_sampler_draw", source=_SOURCE, header=_HEADER,
        input_names=["ids", "weights", "proposals", "keys"], output_names=["result"],
    )


def draw(ids, weights, props, key):
    rows = ids.shape[0]
    threads = rows*32
    result, = _kernel()(
        inputs=[ids, weights, props, key], template=[("Rows", rows)],
        grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(4,)], output_dtypes=[mx.uint32],
    )
    return result
