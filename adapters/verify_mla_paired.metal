// Each group computes two query rows for eight heads. Key and value fragments
// are loaded once per SIMD group while the two rows retain separate accumulators.
constexpr int DK = 576, C = 64;
const int t = thread_position_in_threadgroup.x;
const int group = t / 32;
const int lane = t % 32;
const int base = threadgroup_position_in_grid.y * 2 * Heads + threadgroup_position_in_grid.x * 8;
const int iwg = threadgroup_position_in_grid.z;
const int length = Lv[0] + threadgroup_position_in_grid.y * 2 + 1;
const int tiles = (length + C - 1) / C;
const int first = iwg * tiles / NWGv, last = (iwg + 1) * tiles / NWGv;
const float scale = sc[0];

threadgroup bfloat16_t queries[2 * 8 * DK], probs[2 * 8 * C];
threadgroup float scores[2 * 8 * C], diag[2 * 64], factors[2 * 8];
for (int i = t; i < 16 * (DK / 4); i += 256) {
    const int row = i / (DK / 4), channel = i % (DK / 4) * 4;
    const int src = base + row / 8 * Heads + row % 8;
    for (int j = 0; j < 4; ++j)
        queries[row * DK + channel + j] = channel < 512
            ? qn[src * 512 + channel + j] : qe[src * 64 + channel + j - 512];
}
if (t < 128) diag[t] = 0.0f;
const int query = t / 128, head = (t / 16) % 8, col = (t % 16) * 4;
const int row = query * 8 + head;
float maximum = -3.0e38f / 2, total = 0.0f;
simdgroup_matrix<float, 8, 8> out_a[8], out_b[8];
for (int i = 0; i < 8; ++i) {
    out_a[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    out_b[i] = simdgroup_matrix<float, 8, 8>(0.0f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int tile = first; tile < last; ++tile) {
    const int token = tile * C;
    {
        simdgroup_matrix<float, 8, 8> a(0.0f), b(0.0f);
        simdgroup_matrix<bfloat16_t, 8, 8> qa, qb, k;
        const device bfloat16_t* kv = lat + long(token + group * 8) * 512;
        const device bfloat16_t* pos = ext + long(token + group * 8) * 64;
        for (int i = 0; i < 64; ++i) {
            simdgroup_load(k, kv + 8 * i, 512, ulong2(0, 0), true);
            simdgroup_load(qa, queries + 8 * i, DK);
            simdgroup_load(qb, queries + 8 * DK + 8 * i, DK);
            simdgroup_multiply_accumulate(a, qa, k, a);
            simdgroup_multiply_accumulate(b, qb, k, b);
        }
        for (int i = 0; i < 8; ++i) {
            simdgroup_load(k, pos + 8 * i, 64, ulong2(0, 0), true);
            simdgroup_load(qa, queries + 512 + 8 * i, DK);
            simdgroup_load(qb, queries + 8 * DK + 512 + 8 * i, DK);
            simdgroup_multiply_accumulate(a, qa, k, a);
            simdgroup_multiply_accumulate(b, qb, k, b);
        }
        simdgroup_store(a, scores + group * 8, C);
        simdgroup_store(b, scores + 8 * C + group * 8, C);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[4];
    for (int i = 0; i < 4; ++i) {
        s[i] = scores[row * C + col + i] * scale;
        if (token + col + i >= length + query) s[i] = -INFINITY;
    }
    float peak = s[0];
    for (int i = 1; i < 4; ++i) peak = max(peak, s[i]);
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 2));
    peak = max(peak, simd_shuffle_xor(peak, 4));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    const float next = max(maximum, peak);
    const float factor = metal::exp(maximum - next);
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float p = metal::exp(s[i] - next);
        sum += p;
        probs[row * C + col + i] = bfloat16_t(p);
    }
    total = total * factor + sum;
    maximum = next;
    if (t % 16 == 0) {
        factors[row] = factor;
        diag[query * 64 + head * 9] = factor;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tile != first && !simd_all(factors[lane % 8] == 1.0f)) {
        simdgroup_matrix<float, 8, 8> d;
        simdgroup_load(d, diag, 8);
        for (int i = 0; i < 8; ++i) {
            simdgroup_matrix<float, 8, 8> result;
            simdgroup_multiply(result, d, out_a[i]);
            out_a[i] = result;
        }
    }
    if (tile != first && !simd_all(factors[8 + lane % 8] == 1.0f)) {
        simdgroup_matrix<float, 8, 8> d;
        simdgroup_load(d, diag + 64, 8);
        for (int i = 0; i < 8; ++i) {
            simdgroup_matrix<float, 8, 8> result;
            simdgroup_multiply(result, d, out_b[i]);
            out_b[i] = result;
        }
    }
    for (int k = 0; k < 8; ++k) {
        simdgroup_matrix<bfloat16_t, 8, 8> pa, pb;
        simdgroup_load(pa, probs + k * 8, C);
        simdgroup_load(pb, probs + 8 * C + k * 8, C);
        const device bfloat16_t* v = lat + long(token + k * 8) * 512 + group * 64;
        for (int i = 0; i < 8; ++i) {
            simdgroup_matrix<bfloat16_t, 8, 8> value_tile;
            simdgroup_load(value_tile, v + i * 8, 512);
            simdgroup_multiply_accumulate(out_a[i], pa, value_tile, out_a[i]);
            simdgroup_multiply_accumulate(out_b[i], pb, value_tile, out_b[i]);
        }
    }
}
total += simd_shuffle_xor(total, 1);
total += simd_shuffle_xor(total, 2);
total += simd_shuffle_xor(total, 4);
total += simd_shuffle_xor(total, 8);
for (int i = 0; i < 8; ++i) {
    device float* dst = part + (long(base) * NWGv + iwg) * 512 + group * 64 + i * 8;
    simdgroup_store(out_a[i], dst, ulong(NWGv) * 512);
    simdgroup_store(out_b[i], dst + long(Heads) * NWGv * 512, ulong(NWGv) * 512);
}
if (t % 16 == 0) {
    const int rid = base + query * Heads + head;
    smo[(rid * NWGv + iwg) * 2] = total;
    smo[(rid * NWGv + iwg) * 2 + 1] = maximum;
}
