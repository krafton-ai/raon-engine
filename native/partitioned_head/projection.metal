#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp;


struct Choice { float value; uint token; };

inline Choice best_in_simd(Choice a) {
    float maximum = simd_max(a.value);
    uint token = simd_min(a.value == maximum ? a.token : 0xffffffffu);
    return Choice{maximum, token};
}

inline bool precedes(Choice a, Choice b) {
    return a.value > b.value || (a.value == b.value && a.token < b.token);
}

inline void insert(thread Choice& a, thread Choice& b, Choice value) {
    if (precedes(value, a)) {
        b = a;
        a = value;
    } else if (precedes(value, b)) {
        b = value;
    }
}

kernel void prepare_input(
    const device ushort* input [[buffer(0)]], device half* half_input [[buffer(1)]],
    device uint* guard [[buffer(2)]], constant uint& live_rows [[buffer(3)]],
    constant ushort* input_order [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
float squares = 0;
float errors = 0;
float tail_squares = 0;
uint invalid = 0;
for (uint i = tid; i < 2560; i += 128) {
    const float value = row < live_rows ? as_type<float>(uint(input[row*2560 + uint(input_order[i/32])*32 + i%32]) << 16) : 0.0f;
    half v = half(value);
    if (abs(float(v)) < 0x1.0p-14f) v = half(0);
    if (i < 2048) half_input[row*2048+i] = v;
    else half_input[8*2048+row*512+i-2048] = v;
    const float delta = value - float(v);
    errors += delta * delta;
    squares += value * value;
    if (i >= 2048) tail_squares += float(v) * float(v);
    invalid |= !isfinite(value) || !isfinite(float(v));
}
squares = simd_sum(squares);
errors = simd_sum(errors);
tail_squares = simd_sum(tail_squares);
invalid = simd_max(invalid);
threadgroup float partial[4];
threadgroup float conversion[4];
threadgroup float tail_group[4];
threadgroup uint flags[4];
if (lane == 0) {
    partial[group] = squares;
    conversion[group] = errors;
    flags[group] = invalid;
    tail_group[group] = tail_squares;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
    guard[row*4] = as_type<uint>(sqrt(partial[0]+partial[1]+partial[2]+partial[3]));
    guard[row*4+1] = as_type<uint>(sqrt(conversion[0]+conversion[1]+conversion[2]+conversion[3]));
    guard[row*4+2] = flags[0] | flags[1] | flags[2] | flags[3];
    guard[row*4+3] = as_type<uint>(sqrt(tail_group[0]+tail_group[1]+tail_group[2]+tail_group[3]));
}
}

inline float rounded_bf16(float value) {
    const uint bits = as_type<uint>(value);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

inline bool separated_after_rounding(float winner, float runner, float error) {
    const float lower = rounded_bf16(nextafter(winner - error, -INFINITY));
    const float upper = rounded_bf16(nextafter(winner + error, INFINITY));
    const float runner_upper = rounded_bf16(nextafter(runner + error, INFINITY));
    // If the BF16 normalizer lies in [lower - 1, upper + 13.5], the winner
    // and a runner clipped to lower - 0.25 stay within [-15.25, 1] after
    // subtracting it. Their separation exceeds a BF16 rounding interval.
    return upper - lower <= 1.5f && lower - runner_upper > 0.25f;
}

kernel void reduce_choices(
    const device Choice* input [[buffer(0)]], device uint* output [[buffer(1)]],
    const device uint* guard [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_id [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Tiles = 259840 / 16;
    Choice best{-INFINITY, 0xffffffffu}, second = best;
    for (uint tile = thread_id; tile < Tiles; tile += 128) {
        uint i = 2 * (tile * 8 + row);
        insert(best, second, input[i]);
        insert(best, second, input[i+1]);
    }
    Choice winner = best_in_simd(best);
    Choice runner = best_in_simd(best.token == winner.token ? second : best);
    threadgroup Choice pairs[8];
    if (lane == 0) {
        pairs[group*2] = winner;
        pairs[group*2+1] = runner;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group != 0) return;
    best = lane < 4 ? pairs[lane*2] : Choice{-INFINITY, 0xffffffffu};
    second = lane < 4 ? pairs[lane*2+1] : Choice{-INFINITY, 0xffffffffu};
    winner = best_in_simd(best);
    runner = best_in_simd(best.token == winner.token ? second : best);
    if (lane == 0) {
        const float norm = as_type<float>(guard[row*4]);
        const float error = as_type<float>(guard[row*4+1]);
        // The frozen output table has row L2 norms below 2.25.
        // Include rounding in both dot products, the half-conversion error and a
        // fixed margin for BF16 rounding and normalization in this score range.
        const float bound = (norm + error) * 0.0015f + error * 2.27f + 1e-6f;
        const bool valid = guard[row*4+2] == 0 && isfinite(norm) && isfinite(error)
            && isfinite(winner.value) && isfinite(runner.value)
            && abs(winner.value) <= 128.0f && abs(runner.value) <= 128.0f
            && (winner.value - runner.value > 2.0f * bound + 2.0f
                || separated_after_rounding(winner.value, runner.value, bound));
        output[row] = valid ? winner.token : 0xffffffffu;
    }
}

kernel void project_prefix(device half *x [[buffer(0)]],
                    device uchar *w [[buffer(1)]],
                    device float* partial_scores [[buffer(2)]],
                    device uchar *s [[buffer(3)]],
                    device Choice* winners [[buffer(4)]],
                    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int K = 2048, N = 259840, Rows = 8, Columns = 32;
    using Shape = dextents<int, 2>;
    using Scale = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using MXFP8 = tensor<device metal_fp8_e4m3_format, Shape, tensor_inline, Scale>;
    const uint first = tile * Columns;
    auto inputs = tensor(x, Shape{K, Rows}, array<int, 2>{1, K});
    Scale plane(s + first * (K / 32));
    MXFP8 weights(w + first * K, Shape{K, Columns}, array<int, 2>{1, K}, plane);
    constexpr auto desc = tensor_ops::matmul2d_descriptor(Rows, Columns, K, false, true, false);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto partial = op.get_destination_cooperative_tensor<decltype(inputs), MXFP8, float>();
    op.run(inputs, weights, partial);


    threadgroup float score[Rows * Columns];
    #pragma unroll
    for (uint i = 0; i < partial.get_capacity(); ++i) {
        if (!partial.is_valid_element(i)) continue;
        auto coordinate = partial.get_multidimensional_index(i);
        const uint cell = coordinate[1] * Columns + coordinate[0];
        score[cell] = partial[i];
        partial_scores[tile * Rows * Columns + cell] = partial[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint row = 0; row < Rows; ++row) {
        Choice best = best_in_simd(Choice{score[row * Columns + lane], first + lane});
        if (lane == 0) winners[tile * Rows + row] = best;
    }
}

inline float decode_e4m3(uchar byte) {
    uint exp = (byte >> 3) & 15u;
    uint fraction = byte & 7u;
    if (exp == 15 && fraction == 7) return NAN;
    float value = exp != 0 ? ldexp(1.0f + float(fraction) * 0.125f, int(exp)-7)
                           : float(fraction) * 0x1.0p-9f;
    return (byte & 128u) ? -value : value;
}

kernel void find_floor(const device Choice* winners [[buffer(0)]],
                       const device half* hidden [[buffer(1)]], const device uchar* tail_weights [[buffer(2)]],
                       const device uchar* tail_scales [[buffer(3)]], const device uint* guard [[buffer(4)]],
                       device float* floors [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint group [[simdgroup_index_in_threadgroup]]) {
    Choice best{-INFINITY, 0xffffffffu}, unused = best;
    for (uint tile = tid; tile < 259840/32; tile += 128) insert(best, unused, winners[tile*8+row]);
    best = best_in_simd(best);
    threadgroup Choice leaders[4];
    threadgroup Choice proposal;
    threadgroup float contributions[4];
    if (lane == 0) leaders[group] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        best = best_in_simd(lane < 4 ? leaders[lane] : Choice{-INFINITY,0xffffffffu});
        if (lane == 0) proposal = best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    if (proposal.token < 259840) {
        for (uint i=tid*4; i<tid*4+4; ++i) {
            float scale = ldexp(1.0f, int(tail_scales[proposal.token*16+i/32])-127);
            sum += float(hidden[8*2048+row*512+i])*decode_e4m3(tail_weights[proposal.token*512+i])*scale;
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) contributions[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const float error = as_type<float>(guard[row*4+1]);
        const float bound = (as_type<float>(guard[row*4]) + error) * 0.0015f + error * 2.27f + 1e-6f;
        floors[row] = proposal.value + contributions[0]+contributions[1]+contributions[2]+contributions[3] - 4.0f*bound - 2.0f;
    }
}

kernel void project_tail(device half *x [[buffer(0)]],
                    device uchar *w [[buffer(1)]],
                    device Choice *y [[buffer(2)]],
                    device uchar *s [[buffer(3)]],
                    const device float* partial_scores [[buffer(4)]],
                    const device float* floors [[buffer(5)]],
                    const device float* norms [[buffer(6)]],
                    const device uint* guard [[buffer(7)]],
                    constant uint& live_rows [[buffer(8)]],
                    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Groups = 2;
    const uint tile = group * Groups + simd_group;
    constexpr int K = 512, N = 259840, Rows = 8, Columns = 16;
    bool needed = false;
    const uint token = tile * Columns + lane;
    const uint prefix_tile = tile * Columns / 32;
    const uint prefix_col = token % 32;
    if (lane < Columns) {
        const float weight_norm = norms[token];
        for (uint row = 0; row < live_rows; ++row) {
            const float upper = partial_scores[(prefix_tile*Rows+row)*32+prefix_col]
                                     + weight_norm * as_type<float>(guard[row*4+3]);
            needed |= !(upper < floors[row]);
        }
    }
    if (!simd_any(needed)) {
        if (lane < Rows * 2) y[tile * Rows * 2 + lane] = Choice{-INFINITY, 0xffffffffu};
        return;
    }
    using Shape = dextents<int, 2>;
    using Scale = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using MXFP8 = tensor<device metal_fp8_e4m3_format, Shape, tensor_inline, Scale>;
    const uint first = tile * Columns;
    auto inputs = tensor(x + 8*2048, Shape{K, Rows}, array<int, 2>{1, K});
    Scale plane(s + first * (K / 32));
    MXFP8 weights(w + first * K, Shape{K, Columns}, array<int, 2>{1, K}, plane);
    constexpr auto desc = tensor_ops::matmul2d_descriptor(Rows, Columns, K, false, true, false);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto partial = op.get_destination_cooperative_tensor<decltype(inputs), MXFP8, float>();
    op.run(inputs, weights, partial);

    threadgroup float by_simd[Groups * Rows * Columns];
    threadgroup float* score=by_simd+simd_group*Rows*Columns;
    #pragma unroll
    for (uint i = 0; i < partial.get_capacity(); ++i) {
        if (!partial.is_valid_element(i)) continue;
        auto coordinate = partial.get_multidimensional_index(i);
        score[coordinate[1] * Columns + coordinate[0]] = partial[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint row = 0; row < Rows; ++row) {
        Choice value{-INFINITY, 0xffffffffu};
        if (lane < Columns) value = Choice{
            partial_scores[(prefix_tile * Rows + row) * 32 + prefix_col] + score[row * Columns + lane], token};
        Choice best = best_in_simd(value);
        Choice runner = best_in_simd(value.token == best.token ? Choice{-INFINITY, 0xffffffffu} : value);
        if (lane == 0) {
            y[2 * (tile * Rows + row)] = best;
            y[2 * (tile * Rows + row) + 1] = runner;
        }
    }
}

kernel void reduce_fused_choices(
    const device Choice* input [[buffer(0)]], device uint* output [[buffer(1)]],
    const device uint* guard [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_id [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Tiles = 259840 / 32;
    Choice best{-INFINITY, 0xffffffffu}, second = best;
    for (uint tile = thread_id; tile < Tiles; tile += 128) {
        uint i = 2 * (tile * 8 + row);
        insert(best, second, input[i]);
        insert(best, second, input[i+1]);
    }
    Choice winner = best_in_simd(best);
    Choice runner = best_in_simd(best.token == winner.token ? second : best);
    threadgroup Choice pairs[8];
    if (lane == 0) {
        pairs[group*2] = winner;
        pairs[group*2+1] = runner;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group != 0) return;
    best = lane < 4 ? pairs[lane*2] : Choice{-INFINITY, 0xffffffffu};
    second = lane < 4 ? pairs[lane*2+1] : Choice{-INFINITY, 0xffffffffu};
    winner = best_in_simd(best);
    runner = best_in_simd(best.token == winner.token ? second : best);
    if (lane == 0) {
        const float norm = as_type<float>(guard[row*4]);
        const float error = as_type<float>(guard[row*4+1]);
        // The frozen output table has row L2 norms below 2.25.
        // Include rounding in both dot products, the half-conversion error and a
        // fixed margin for BF16 rounding and normalization in this score range.
        const float bound = (norm + error) * 0.0015f + error * 2.27f + 1e-6f;
        const bool valid = guard[row*4+2] == 0 && isfinite(norm) && isfinite(error)
            && isfinite(winner.value) && isfinite(runner.value)
            && abs(winner.value) <= 128.0f && abs(runner.value) <= 128.0f
            && (winner.value - runner.value > 2.0f * bound + 2.0f
                || separated_after_rounding(winner.value, runner.value, bound));
        output[row] = valid ? winner.token : 0xffffffffu;
    }
}

kernel void score_hints(const device half* x [[buffer(0)]],
                       const device uchar* first_w [[buffer(1)]],
                       const device uchar* first_scale [[buffer(2)]],
                       const device uchar* rest_w [[buffer(3)]],
                       const device uchar* rest_scale [[buffer(4)]],
                       const device uint* hints [[buffer(5)]], device float* scores [[buffer(6)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simd_group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint index = group*4 + simd_group;
    const uint token = hints[index];
    float sums[8] = {};
    for (uint i = lane*4; i < 2560; i += 128) {
        const bool prefix=i<2048;
        const uint j=prefix?i:i-2048;
        const device uchar* w=prefix?first_w+token*2048:rest_w+token*512;
        const device uchar* scales=prefix?first_scale+token*64:rest_scale+token*16;
        const float scale = ldexp(1.0f,int(scales[j/32])-127);
        float values[4];
        for (uint t=0;t<4;++t) values[t] = decode_e4m3(w[j+t])*scale;
        for (uint row=0;row<8;++row) {
            const device half* input=prefix?x+row*2048:x+8*2048+row*512;
            for (uint t=0;t<4;++t) sums[row]+=float(input[j+t])*values[t];
        }
    }
    for (uint row=0;row<8;++row) {
        const float result=simd_sum(sums[row]);
        if (lane==0) scores[index*8+row]=result;
    }
}

kernel void reduce_hint_floor(const device float* scores [[buffer(0)]],
                              const device uint* guard [[buffer(1)]], device float* floor [[buffer(2)]],
                              constant uint& hint_count [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint group [[simdgroup_index_in_threadgroup]]) {
    const float top = simd_max(tid<hint_count?scores[tid*8+row]:-INFINITY);
    threadgroup float maxima[4];
    if (lane==0) maxima[group]=top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid==0) {
        const float error=as_type<float>(guard[row*4+1]);
        const float bound=(as_type<float>(guard[row*4])+error)*0.0015f+error*2.27f+1e-6f;
        const float best=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
        floor[row]=best-4.0f*bound-2.0f;
    }
}

kernel void project_fused(device half* x [[buffer(0)]],
                    device uchar* first_w [[buffer(1)]],
                    device uchar* first_scale [[buffer(2)]],
                    device uchar* rest_w [[buffer(3)]],
                    device uchar* rest_scale [[buffer(4)]],
                    const device float* floors [[buffer(5)]],
                    const device float* norms [[buffer(6)]],
                    const device uint* guard [[buffer(7)]],
                    device Choice* choices [[buffer(8)]],
                    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int K = 2048, N = 259840, Rows = 8, Columns = 32;
    using Shape = dextents<int, 2>;
    using Scale = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using MXFP8 = tensor<device metal_fp8_e4m3_format, Shape, tensor_inline, Scale>;
    const uint first = tile * Columns;
    auto inputs = tensor(x, Shape{K, Rows}, array<int, 2>{1, K});
    Scale plane(first_scale + first * (K / 32));
    MXFP8 weights(first_w + first * K, Shape{K, Columns}, array<int, 2>{1, K}, plane);
    constexpr auto desc = tensor_ops::matmul2d_descriptor(Rows, Columns, K, false, true, false);
    tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto partial = op.get_destination_cooperative_tensor<decltype(inputs), MXFP8, float>();
    op.run(inputs, weights, partial);


    threadgroup float score[Rows * Columns];
    #pragma unroll
    for (uint i = 0; i < partial.get_capacity(); ++i) {
        if (!partial.is_valid_element(i)) continue;
        auto coordinate = partial.get_multidimensional_index(i);
        const uint cell = coordinate[1] * Columns + coordinate[0];
        score[cell] = partial[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bool needed = false;
    const float weight_norm = norms[first + lane];
    for (uint row = 0; row < Rows; ++row) {
        const float upper = score[row*Columns+lane] + weight_norm * as_type<float>(guard[row*4+3]);
        needed |= !(upper < floors[row]);
    }
    if (!simd_any(needed)) {
        if (lane < Rows*2) choices[tile*Rows*2+lane] = Choice{-INFINITY,0xffffffffu};
        return;
    }
    constexpr int Tail = 512;
    auto rest_input = tensor(x+Rows*K, Shape{Tail,Rows}, array<int,2>{1,Tail});
    Scale tail_plane(rest_scale + first*(Tail/32));
    MXFP8 rest_weights(rest_w+first*Tail,Shape{Tail,Columns},array<int,2>{1,Tail},tail_plane);
    constexpr auto tail_desc = tensor_ops::matmul2d_descriptor(Rows,Columns,Tail,false,true,false);
    tensor_ops::matmul2d<tail_desc,execution_simdgroup> rest_op;
    auto tail = rest_op.get_destination_cooperative_tensor<decltype(rest_input),MXFP8,float>();
    rest_op.run(rest_input,rest_weights,tail);
    #pragma unroll
    for (uint i=0; i<tail.get_capacity(); ++i) {
        if (!tail.is_valid_element(i)) continue;
        auto coord = tail.get_multidimensional_index(i);
        score[coord[1]*Columns+coord[0]] += tail[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint row=0; row<Rows; ++row) {
        Choice value{score[row*Columns+lane],first+lane};
        Choice best=best_in_simd(value);
        Choice runner=best_in_simd(value.token==best.token ? Choice{-INFINITY,0xffffffffu} : value);
        if (lane==0) {
            choices[2*(tile*Rows+row)]=best;
            choices[2*(tile*Rows+row)+1]=runner;
        }
    }
}
