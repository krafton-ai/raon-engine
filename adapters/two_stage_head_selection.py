"""Select the two-stage head's BF16 cutoff four key bits at a time."""
from functools import lru_cache, wraps
import os

import mlx.core as mx


_BUCKETS = r"""
    static_assert(VPER < 256, "byte counters require fewer than 256 keys per thread");
    threadgroup uint bucket_counts[NSG * 16];
    threadgroup uint selected_prefix, remaining_rank;
    if (t == 0) { selected_prefix = 0; remaining_rank = K; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int shift = 12; shift >= 0; shift -= 4) {
        const uint prefix = selected_prefix;
        uint4 packed_counts = uint4(0);
        for (int i = 0; i < VPER; ++i) {
            if ((key[i] >> (shift + 4)) == (prefix >> (shift + 4))) {
                const uint bucket = (key[i] >> shift) & 15u;
                packed_counts[bucket >> 2] += 1u << ((bucket & 3u) * 8);
            }
        }
        for (uint j = 0; j < 16; ++j) {
            const uint count = simd_sum((packed_counts[j >> 2] >> ((j & 3u) * 8)) & 255u);
            if (lane == 0) bucket_counts[j * NSG + sg] = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 16) {
            uint total = 0;
            for (uint j = 0; j < NSG; ++j) total += bucket_counts[t * NSG + j];
            red[t] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint rank = remaining_rank;
            for (int j = 15; j >= 0; --j) {
                if (red[j] >= rank) {
                    selected_prefix = prefix | (uint(j) << shift);
                    remaining_rank = rank;
                    break;
                }
                rank -= red[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint p = selected_prefix;
"""

_ORDER_KEY = "key[i] = (u & 0x80000000u) ? ~u : (u | 0x80000000u);"
_RADIX_START = "    uint p = 0;"
_RADIX_END = "    // p = K-th largest key."


@lru_cache(maxsize=2)
def _kernel(source):
    begin = source.index(_RADIX_START)
    end = source.index(_RADIX_END, begin)
    # BF16 widens exactly to float, so the low 16 key bits carry only the sign mapping.
    source = source[:begin] + _BUCKETS + source[end:]
    source = source.replace(_ORDER_KEY, "key[i] = ((u & 0x80000000u) ? ~u : (u | 0x80000000u)) >> 16;")
    return mx.fast.metal_kernel(name="raon_head_bf16_bucket_select", source=source,
                                input_names=["l4"], output_names=["cand_out"])


def _select(package, head, original, source):
    @wraps(original)
    def select(scores):
        size = scores.size
        threads = package["_HEAD_KERNEL"].get("nt") or int(os.environ.get("RAON_HEAD_THREADS", "1024"))
        if (scores.dtype != mx.bfloat16 or size != 259840 or mx.default_device() != mx.gpu
                or threads not in (512, 1024) or (head.chunks, head.k) not in ((64, 64), (256, 256))):
            return original(scores)

        def run():
            result, = _kernel(source)(
                inputs=[scores.reshape(size)],
                template=[("NV", size), ("C", head.chunks), ("K", head.k), ("NT", threads)],
                grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
                output_shapes=[(head.k,)], output_dtypes=[mx.uint32],
            )
            return result

        return package["_verify_kernel_try"](
            "two_stage_bf16_bucket_select", (size, head.chunks, head.k, threads),
            run, lambda: original(scores),
        )

    return select


def use_bf16_two_stage_selection(package, model):
    """Keep the package's chunk ordering and ties while reducing cutoff passes."""
    heads = getattr(model, "_two_stage_heads", None)
    source = package.get("_HEAD_SELECT_SRC")
    if (heads is None or not isinstance(source, str)
            or any(source.count(marker) != 1 for marker in (_ORDER_KEY, _RADIX_START, _RADIX_END))
            or "_HEAD_KERNEL" not in package or "_verify_kernel_try" not in package):
        return
    for head in heads.heads.values():
        head._select_one = _select(package, head, head._select_one, source)
