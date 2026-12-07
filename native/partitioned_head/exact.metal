

const uint lane = thread_index_in_simdgroup;
const uint token = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
const uint within_group = (lane % 4u) * 8u;
const device bfloat16_t* row = input + lane * 8;
float acc[Rows] = {};
for (uint b = 0; b < 2560; b += 256) {
    float packed[8];
    const uint physical_group = inverse[b/32 + lane/4];
    const bool first = physical_group < 64u;
    const uint group_index = first ? physical_group : physical_group - 64u;
    const device uint8_t* bytes = first
        ? reinterpret_cast<const device uint8_t*>(prefix_weight) + token*2048
        : reinterpret_cast<const device uint8_t*>(tail_weight) + token*512;
    const uint code = first ? prefix_scale[token*64+group_index] : tail_scale[token*16+group_index];
    deq_block<float, 8, 8>(bytes + 32*group_index + within_group, packed);
    const float factor = dequantize_scale<float, 32>(uchar(code));
    for (uint r = 0; r < Rows; ++r) {
        float x[8];
        load_vector<bfloat16_t, float, 8>(row + r * 2560 + b, x);
        acc[r] += qdot_pre<float, 8, 8>(packed, x, factor);
    }
}
for (uint r = 0; r < Rows; ++r) {
    const float total = simd_sum(acc[r]);
    if (lane == 0) result[r * 259840 + token] = bfloat16_t(total);
}
