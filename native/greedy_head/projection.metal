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
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
    float squares = 0;
    float errors = 0;
    uint invalid = 0;
    for (uint i = tid; i < 2560; i += 128) {
        const float value = row < live_rows ? as_type<float>(uint(input[row*2560+i]) << 16) : 0.0f;
        half v = half(value);
        if (abs(float(v)) < 0x1.0p-14f) v = half(0);
        half_input[row*2560+i] = v;
        const float delta = value - float(v);
        errors += delta * delta;
        squares += value * value;
        invalid |= !isfinite(value) || !isfinite(float(v));
    }
    squares = simd_sum(squares);
    errors = simd_sum(errors);
    invalid = simd_max(invalid);
    threadgroup float partial[4];
    threadgroup float conversion[4];
    threadgroup uint flags[4];
    if (lane == 0) {
        partial[group] = squares;
        conversion[group] = errors;
        flags[group] = invalid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        guard[row*3] = as_type<uint>(sqrt(partial[0]+partial[1]+partial[2]+partial[3]));
        guard[row*3+1] = as_type<uint>(sqrt(conversion[0]+conversion[1]+conversion[2]+conversion[3]));
        guard[row*3+2] = flags[0] | flags[1] | flags[2] | flags[3];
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
        const float norm = as_type<float>(guard[row*3]);
        const float error = as_type<float>(guard[row*3+1]);
        // The frozen output table has row L2 norms below 2.25.
        // Include rounding in both dot products, the half-conversion error and a
        // fixed margin for BF16 rounding and normalization in this score range.
        const float bound = (norm + error) * 0.0015f + error * 2.27f + 1e-6f;
        const bool valid = guard[row*3+2] == 0 && isfinite(norm) && isfinite(error)
            && isfinite(winner.value) && isfinite(runner.value)
            && abs(winner.value) <= 128.0f && abs(runner.value) <= 128.0f
            && (winner.value - runner.value > 2.0f * bound + 2.0f
                || separated_after_rounding(winner.value, runner.value, bound));
        output[row] = valid ? winner.token : 0xffffffffu;
    }
}

kernel void project(device half *x [[buffer(0)]],
                    device uchar *w [[buffer(1)]],
                    device Choice *y [[buffer(2)]],
                    device uchar *s [[buffer(3)]],
                    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int K = 2560, Rows = 8, Columns = 32;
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
        score[coordinate[1] * Columns + coordinate[0]] = partial[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint row = 0; row < Rows; ++row) {
        Choice value{score[row * Columns + lane], first + lane};
        Choice best = best_in_simd(value);
        Choice runner = best_in_simd(value.token == best.token ? Choice{-INFINITY, 0xffffffffu} : value);
        if (lane == 0) {
            y[2 * (tile * Rows + row)] = best;
            y[2 * (tile * Rows + row) + 1] = runner;
        }
    }
}
