const uint lane = thread_index_in_simdgroup;
const uint token_start = (threadgroup_position_in_grid.x * Groups + simdgroup_index_in_threadgroup) * Results;
const uint within_group = (lane % 4u) * 8u;
const device bfloat16_t* row = input + lane * 8;
float acc[Rows][Results] = {};
for (uint b = 0; b < 2560; b += 256) {
    const uint physical_group = inverse[b/32 + lane/4];
    const bool first = physical_group < 64u;
    const uint group = first ? physical_group : physical_group - 64u;
    float packed[Results][8], factors[Results];
    for (uint t = 0; t < Results; ++t) {
        const uint token = token_start + t;
        const device uint8_t* bytes = first
            ? reinterpret_cast<const device uint8_t*>(prefix_weight) + token*2048
            : reinterpret_cast<const device uint8_t*>(tail_weight) + token*512;
        const uchar code = first ? prefix_scale[token*64+group] : tail_scale[token*16+group];
        deq_block<float, 8, 8>(bytes + 32*group + within_group, packed[t]);
        factors[t] = dequantize_scale<float, 32>(code);
    }
    for (uint r = 0; r < Rows; ++r) {
        float x[8];
        load_vector<bfloat16_t, float, 8>(row + r * 2560 + b, x);
        for (uint t = 0; t < Results; ++t)
            acc[r][t] += qdot_pre<float, 8, 8>(packed[t], x, factors[t]);
    }
}
for (uint r = 0; r < Rows; ++r) {
    for (uint t = 0; t < Results; ++t) {
        const float total = simd_sum(acc[r][t]);
        if (lane == 0) result[r * 259840 + token_start + t] = bfloat16_t(total);
    }
}
