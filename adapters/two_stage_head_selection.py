"""Select the two-stage head's BF16 cutoff four key bits at a time."""
from functools import lru_cache, wraps
import os

import mlx.core as mx


_BUCKETS = r"""
    static_assert(VPER < 256, "byte counters require fewer than 256 keys per thread");
    constexpr uint BucketSimdGroups = NT / 32;
    threadgroup uint bucket_counts[BucketSimdGroups * 16];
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
            if (lane == 0) bucket_counts[j * BucketSimdGroups + sg] = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 16) {
            uint total = 0;
            for (uint j = 0; j < BucketSimdGroups; ++j) total += bucket_counts[t * BucketSimdGroups + j];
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


def _resize_legacy_source(source):
    """Keep the same chunk and candidate order with a smaller threadgroup."""
    markers = (
        ("const uint j = t ^ stride;", "const uint j = i ^ stride;"),
        ("if (j > t)", "if (j > i)"),
        ("(t & size)", "(i & size)"),
        ("cmv[t]", "cmv[i]"),
        ("cmi[t]", "cmi[i]"),
    )
    start = source.index("            const uint j = t ^ stride;")
    end = source.index("            threadgroup_barrier", start)
    exchanges = source[start:end]
    for old, new in markers:
        exchanges = exchanges.replace(old, new)
    exchanges = "".join("    " + line for line in exchanges.splitlines(keepends=True))
    source = source[:start] + "            for (uint i = t; i < 1024; i += NT) {\n" + exchanges + "            }\n" + source[end:]
    return (source.replace("c += 32", "c += NT / 32")
            .replace("VPER = TOT / 1024", "VPER = TOT / NT")
            .replace("s2 < 32", "s2 < NT / 32"))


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
    smaller_source = source
    if "VPER = TOT / 1024" in source:
        try:
            smaller_source = _resize_legacy_source(source)
        except ValueError:
            smaller_source = None
    preferred = None

    @wraps(original)
    def select(scores):
        nonlocal preferred
        size = scores.size
        threads = preferred or package["_HEAD_KERNEL"].get("nt") or int(os.environ.get("RAON_HEAD_THREADS", "1024"))
        if (scores.dtype != mx.bfloat16 or size != 259840 or mx.default_device() != mx.gpu
                or threads not in (512, 1024) or (head.chunks, head.k) not in ((64, 64), (256, 256))):
            return original(scores)

        def launch(count, kernel_source, fallback):
            return package["_verify_kernel_try"](
                "two_stage_bf16_bucket_select" if count == 1024 else "two_stage_bf16_bucket_select_small",
                (size, head.chunks, head.k, count),
                lambda: _kernel(kernel_source)(
                    inputs=[scores.reshape(size)],
                    template=[("NV", size), ("C", head.chunks), ("K", head.k), ("NT", count)],
                    grid=(count, 1, 1), threadgroup=(count, 1, 1),
                    output_shapes=[(head.k,)], output_dtypes=[mx.uint32],
                )[0],
                fallback,
            )

        def smaller():
            nonlocal preferred
            if smaller_source is None:
                return original(scores)
            preferred = 512
            return launch(512, smaller_source, lambda: original(scores))

        if threads == 512:
            return smaller()
        try:
            return launch(1024, source, smaller)
        except ValueError as exc:
            if "threads per threadgroup" not in str(exc).lower():
                raise
            return smaller()

    return select


def use_bf16_two_stage_selection(package, model, *, legacy_only=False):
    """Keep the package's chunk ordering and ties while reducing cutoff passes."""
    heads = getattr(model, "_two_stage_heads", None)
    source = package.get("_HEAD_SELECT_SRC")
    if (heads is None or not isinstance(source, str)
            or (legacy_only and "VPER = TOT / 1024" not in source)
            or any(source.count(marker) != 1 for marker in (_ORDER_KEY, _RADIX_START, _RADIX_END))
            or "_HEAD_KERNEL" not in package or "_verify_kernel_try" not in package):
        return
    for head in heads.heads.values():
        head._select_one = _select(package, head, head._select_one, source)


_INDEXED_RESCORE = r"""
const uint lane = thread_index_in_simdgroup;
const uint first = (2 * threadgroup_position_in_grid.x + simdgroup_index_in_threadgroup) * 2;
float accumulators[2] = {};
#ifndef PARTITIONED
const device uint8_t* weights = reinterpret_cast<const device uint8_t*>(weight);
#endif
for (uint k = 0; k < 2560; k += 256) {
    float input[8];
    load_vector<bfloat16_t, float, 8>(hidden + k + lane * 8, input);
    for (uint i = 0; i < 2; ++i) {
        const size_t token = ids[first + i];
#ifdef PARTITIONED
        const uint slot = inverse[k / 32 + lane / 4];
        const bool in_prefix = slot < 64;
        const uint group = in_prefix ? slot : slot - 64;
        const uint within = (lane % 4) * 8;
        const device uint8_t* row = in_prefix
            ? reinterpret_cast<const device uint8_t*>(prefix) + token * 2048 + group * 32 + within
            : reinterpret_cast<const device uint8_t*>(tail) + token * 512 + group * 32 + within;
        const uchar code = in_prefix ? prefix_scale[token * 64 + group] : tail_scale[token * 16 + group];
        const float scale = dequantize_scale<float, 32>(code);
#else
        const device uint8_t* row = weights + token * 2560 + k + lane * 8;
        const float scale = dequantize_scale<float, 32>(scales[token * 80 + k / 32 + lane / 4]);
#endif
        accumulators[i] += qdot<float, 8, 8>(row, input, scale);
    }
}
for (uint i = 0; i < 2; ++i) {
    const float value = simd_sum(accumulators[i]);
    if (lane == 0) exact[first + i] = bfloat16_t(value);
}
"""


@lru_cache(maxsize=2)
def _indexed_rescore_kernel(header, partitioned):
    if partitioned:
        return mx.fast.metal_kernel(
            name="raon_partitioned_mxfp8_indexed_rescore", source=_INDEXED_RESCORE,
            header="#define PARTITIONED 1\n" + header,
            input_names=["hidden", "prefix", "prefix_scale", "tail", "tail_scale", "inverse", "ids"],
            output_names=["exact"],
        )
    return mx.fast.metal_kernel(
        name="raon_two_stage_mxfp8_indexed_rescore", source=_INDEXED_RESCORE, header=header,
        input_names=["hidden", "weight", "scales", "ids"], output_names=["exact"],
    )


_MERGE_INDEXED_HEAD = r"""
const uint lane = thread_position_in_threadgroup.x;
const uint start = threadgroup_position_in_grid.x * 256u;
const uint token = start + lane;
threadgroup ushort selected[256];
selected[lane] = K;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane < K) {
    const uint id = ids[lane];
    if (id >= start && id < start + 256u) selected[id - start] = ushort(lane);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const ushort candidate = selected[lane];
if (candidate < K) {
    logits[token] = exact[candidate];
} else if constexpr (Tail) {
    const bfloat16_t value = scores[token];
    logits[token] = (metal::isnan(float(value)) || value < cutoff[0]) ? value : cutoff[0];
} else {
    logits[token] = cutoff[0];
}
"""


@lru_cache(maxsize=1)
def _merge_indexed_head_kernel():
    return mx.fast.metal_kernel(
        name="raon_two_stage_mxfp8_merge_indexed_head", source=_MERGE_INDEXED_HEAD,
        input_names=["scores", "exact", "ids", "cutoff"], output_names=["logits"],
    )


def use_indexed_two_stage_rescore(package, model, offload, remember_hint, *, partitioned=False):
    """Read candidate weights in place during single-token fallback."""
    head = model.lm_head
    if partitioned:
        weights = [head.prefix, head.prefix_scale, head.tail, head.tail_scale, head.inverse]
    else:
        if (getattr(head, "mode", None), getattr(head, "group_size", None), getattr(head, "bits", None)) != ("mxfp8", 32, 8):
            return
        weight, scales = head["weight"], head["scales"]
        if weight.shape != (259840, 640) or scales.shape != (259840, 80):
            return
        weights = [weight, scales]
    if not all(name in package for name in ("_MLX_QMV_SRC", "_MR_SRC", "_verify_kernel_try")):
        return
    vocabulary = weights[0].shape[0]
    kernel = _indexed_rescore_kernel("#define METAL_FUNC inline\n" + package["_MLX_QMV_SRC"] + package["_MR_SRC"],
                                     partitioned)
    original = package["_output_head"]

    def output(owner, hidden):
        if owner is model and offload.plain_decode:
            remember_hint(None)
        stage = owner.__dict__.get("_two_stage_head")
        if (owner is not model or not offload.plain_decode or package["_STATE"].verify
                or stage is None or stage.head is not head or stage.k not in (64, 256)
                or hidden.dtype != mx.bfloat16 or hidden.size != 2560):
            return original(owner, hidden)

        def compute():
            x = hidden.reshape(1, 2560)
            scores = mx.quantized_matmul(x, stage.w, stage.s, stage.b, transpose=True,
                                         group_size=64, bits=2, mode="affine")
            ids = stage._select_one(scores)
            exact, = kernel(inputs=[x, *weights, ids], grid=(16 * stage.k, 1, 1),
                            threadgroup=(64, 1, 1), output_shapes=[(stage.k,)], output_dtypes=[hidden.dtype])
            if stage.tail:
                cutoff = mx.sort(exact)[-64].reshape(1)
            else:
                cutoff = mx.full((1,), -mx.inf, dtype=exact.dtype)
            logits, = _merge_indexed_head_kernel()(
                inputs=[scores.reshape(-1).astype(exact.dtype), exact, ids, cutoff],
                template=[("K", stage.k), ("Tail", stage.tail)],
                grid=(vocabulary, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(vocabulary,)], output_dtypes=[exact.dtype],
            )
            remember_hint((ids, stage.tail))
            return logits.reshape(*hidden.shape[:-1], vocabulary)

        return package["_verify_kernel_try"]("two_stage_mxfp8_indexed_rescore", (stage.k,), compute,
                                             lambda: original(owner, hidden))

    package["_output_head"] = output
