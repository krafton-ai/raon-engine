const uint length = uint(ctx_k_shape[2]);
const uint stride = length + Rows;
const uint index = thread_position_in_grid.x / 32;
const uint lane = thread_index_in_simdgroup;
const uint channel = 4 * lane;
if (index < 5 * length) {
    const uint head = index / length, token = index % length;
    const uint dst = (head * stride + token) * 128 + channel;
    const ulong kb = head * ctx_k_strides[1] + token * ctx_k_strides[2];
    const ulong vb = head * ctx_v_strides[1] + token * ctx_v_strides[2];
    for (uint i = 0; i < 4; ++i) {
        k_out[dst+i] = ctx_k[kb+(channel+i)*ctx_k_strides[3]];
        v_out[dst+i] = ctx_v[vb+(channel+i)*ctx_v_strides[3]];
    }
    return;
}
const uint token_head = index - 5 * length;
const uint token = token_head / 25;
if (token >= Rows) return;
const uint head = token_head % 25;
const bool query = head < 20;
const uint local_head = query ? head : head - 20;
const uint heads = query ? 20 : 5;
const device bfloat16_t* first = (query ? q_raw : k_raw) + (token * heads + local_head) * 128;
const device bfloat16_t* gain = query ? q_gain : k_gain;
device bfloat16_t* out = query ? q_out + (local_head * Rows + token) * 128
                               : k_out + (local_head * stride + length + token) * 128;
float normalized[4];
float values[4];
float sum = 0.0f;
for (uint i = 0; i < 4; ++i) {
    values[i] = float(first[channel+i]);
    sum += values[i]*values[i];
}
const float rstd = metal::precise::rsqrt(simd_sum(sum) / 128.0f + eps);
for (uint i = 0; i < 4; ++i) {
    const float unit = float(bfloat16_t(values[i] * rstd));
    normalized[i] = float(bfloat16_t(unit * float(gain[channel+i])));
}
for (uint i = 0; i < 4; ++i) {
    const uint d = channel+i;
    const float pos = float(int(token) + offset);
    const float frequency = metal::exp2(-float(d % 64) / 64.0f * log2_base);
    const float angle = pos * frequency;
    const float c = metal::fast::cos(angle);
    const float s = metal::fast::sin(angle);
    const float x = normalized[i];
    const float pair = simd_shuffle_xor(x,16);
    out[d] = bfloat16_t(d < 64 ? x*c-pair*s : pair*s+x*c);
    if (!query) v_out[(local_head * stride + length + token) * 128 + d] = v_raw[(token*5+local_head)*128 + d];
}
