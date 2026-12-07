"""Batch the established long-context MLA split and combine operations."""
from functools import lru_cache
from pathlib import Path

import mlx.core as mx


_REQUIRED = ("_MLA_FUSED_ON", "_MLA_FUSED_MIN_L", "_MLA_FUSED_NWG", "_mla_fused_decode", "make_src1")


def _stage_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("unsupported fused MLA source")
        source = source.replace(old, new)
    edit("    const int hb = threadgroup_position_in_grid.x;",
         """    const int hb = threadgroup_position_in_grid.x;
    const int query_row = threadgroup_position_in_grid.y;
    const int head_base = query_row * Heads + hb * 8;""")
    edit("    const int Lk = Lv[0];", "    const int Lk = Lv[0] + query_row + 1;")
    edit("qn[(hb * 8 + r) * 512 + e + u]", "qn[(head_base + r) * 512 + e + u]")
    edit("qe[(hb * 8 + r) * 64 + (e + u - 512)]", "qe[(head_base + r) * 64 + (e + u - 512)]")
    edit("((long)(hb * 8) * NWGv + iwg)", "((long)head_base * NWGv + iwg)")
    edit("const int rid = hb * 8 + r;", "const int rid = head_base + r;")
    # The first eight query fragments are the same for every token tile in this group.
    tile = "    for (int c = c0; c < c1; ++c) {"
    edit(tile, """
    simdgroup_matrix<bfloat16_t, 8, 8> query_latent[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        simdgroup_load(query_latent[i], sq + 8 * i, DK);
""" + tile)
    latent_loop = "            for (int i = 0; i < 64; ++i) {"
    start = source.index(latent_loop)
    end = source.index("            }", start) + len("            }")
    loop = source[start:end]
    cached = loop.replace(latent_loop, "            #pragma unroll\n            for (int i = 0; i < 8; ++i) {")
    load = "                simdgroup_load(mq, sq + 8 * i, DK);"
    if cached.count(load) != 1:
        raise ValueError("unsupported fused MLA query loop")
    cached = cached.replace(load, "                mq = query_latent[i];")
    remaining = loop.replace(latent_loop, "            for (int i = 8; i < 64; ++i) {")
    edit(loop, cached + "\n" + remaining)
    # The first tile has no previous output to scale. A unit diagonal also leaves it intact.
    edit("        {\n            for (int e = tiisg;",
         "        if (c != c0 && !simd_all(sMS[tiisg % 8] == 1.0f)) {\n"
         "            for (int e = tiisg;")
    return source


_REDUCE = r"""
const uint rid = threadgroup_position_in_grid.x;
const uint t = thread_position_in_threadgroup.x;
threadgroup float weight[NWGv];
if (t < NWGv) {
    float m = -3.0e38f;
    for (uint w = 0; w < NWGv; ++w) m = max(m, smi[(rid * NWGv + w) * 2 + 1]);
    weight[t] = metal::exp(smi[(rid * NWGv + t) * 2 + 1] - m);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float den = 0.0f;
for (uint w = 0; w < NWGv; ++w) den += smi[(rid * NWGv + w) * 2] * weight[w];
den = (den == 0.0f) ? 0.0f : 1.0f / den;
float total[4] = {};
for (uint w = 0; w < NWGv; ++w) {
    const float factor = weight[w];
    const long base = ((long)rid * NWGv + w) * 512 + t;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) total[i] += parti[base + i * 128] * factor;
}
#pragma unroll
for (uint i = 0; i < 4; ++i)
    o[rid * 512 + t + i * 128] = bfloat16_t(total[i] * den);
"""



def _stage_kernel(name, source):
    return mx.fast.metal_kernel(
        name=name, input_names=["qn", "qe", "lat", "ext", "sc", "Lv"],
        output_names=["part", "smo"], source=source, header="#include <metal_simdgroup_matrix>" + chr(10),
    )


@lru_cache(maxsize=1)
def _paired_stage():
    source = Path(__file__).with_name("verify_mla_paired.metal").read_text()
    return _stage_kernel("raon_mla_paired_long_verify", source)


@lru_cache(maxsize=2)
def _kernels(source):
    stage = _stage_kernel("raon_mla_long_verify_batch", source)
    reduce = mx.fast.metal_kernel(
        name="raon_mla_long_reduce_shared_weights", input_names=["parti", "smi"],
        output_names=["o"], source=_REDUCE,
    )
    return stage, reduce


def prepare(package):
    if (not all(key in package for key in _REQUIRED) or not package["_MLA_FUSED_ON"]
            or package["_MLA_FUSED_NWG"] != 32 or mx.default_device() != mx.gpu):
        return None
    try:
        return _kernels(_stage_source(package["make_src1"](64)))
    except ValueError:
        return None


def eligible(package, layer, x, cache):
    batch, rows, _ = x.shape
    if (not package["_STATE"].verify or batch != 1 or not 2 <= rows <= 24 or x.dtype != mx.bfloat16
            or type(cache) is not package["KVCache"] or not isinstance(cache.offset, int)
            or cache.offset < package["_MLA_FUSED_MIN_L"] or layer.latent_dim != 512
            or layer.extra != 64 or layer.num_heads % 8 or not package["_exact_enabled"]()):
        return False
    # The established shader reads complete 64-token tiles and masks invalid keys.
    cap = (cache.offset + rows + 63) // 64 * 64
    return (cache.keys.dtype == cache.values.dtype == layer.embed_q.weight.dtype == mx.bfloat16
            and min(cache.keys.shape[2], cache.values.shape[2]) >= cap)


def _attention(package, kernels, q, relative, keys, position, offset, scale, *, rows_per_group=1):
    stage, reduce = kernels
    _, heads, rows, _ = q.shape
    groups = package["_MLA_FUSED_NWG"]
    fp = package["_constant"](
        package["_MMA_CONST"], ("fused_scale", scale), lambda: mx.array([scale], mx.float32),
    )
    query = q.transpose(0, 2, 1, 3).reshape(rows * heads, 512)
    rotary = relative.transpose(0, 2, 1, 3).reshape(rows * heads, 64)
    part, sums = stage(
        inputs=[query, rotary, keys.reshape(-1, 512), position.reshape(-1, 64), fp, mx.array([offset], mx.int32)],
        template=[("NWGv", groups), ("Heads", heads)],
        grid=(128 * rows_per_group * (heads // 8), rows // rows_per_group, groups),
        threadgroup=(128 * rows_per_group, 1, 1),
        output_shapes=[(rows * heads * groups * 512,), (rows * heads * groups * 2,)],
        output_dtypes=[mx.float32, mx.float32],
    )
    output, = reduce(
        inputs=[part, sums], template=[("NWGv", groups)], grid=(128 * heads * rows, 1, 1),
        threadgroup=(128, 1, 1), output_shapes=[(rows * heads * 512,)], output_dtypes=[mx.bfloat16],
    )
    return output.reshape(1, rows, heads, 512).transpose(0, 2, 1, 3)


def verify(package, kernels, layer, x, cache, *, pair_rows=False, output_projection=None):
    rows, heads = x.shape[1], layer.num_heads
    names = ("q_a_proj", "kv_a_proj_with_mqa", "g_proj") if layer.use_gate else ("q_a_proj", "kv_a_proj_with_mqa")
    qa, kva, *gate = package["_project"](layer, names, x)
    q = layer.q_b_proj(layer.q_a_layernorm(qa))
    q = q.reshape(1, rows, heads, layer.nope + layer.extra).transpose(0, 2, 1, 3)
    core, relative = mx.split(q, [layer.nope], axis=-1)

    latent, extra = mx.split(kva, [layer.latent_dim], axis=-1)
    offset = cache.offset
    latent, extra = cache.update_and_fetch(layer.kv_a_layernorm(latent)[:, None], extra[:, None])
    package["_bound_cache_graph"](cache, ("offset", "left_padding"))

    def batched(attention_kernels, rows_per_group=1):
        cap = (offset + rows + 63) // 64 * 64
        keys, position = cache.keys[:, :, :cap], cache.values[:, :, :cap]
        embedded = layer.embed_q(core.transpose(2, 1, 0, 3)).transpose(2, 1, 0, 3)
        attended = _attention(
            package, attention_kernels, embedded, relative, keys, position, offset, layer.scale,
            rows_per_group=rows_per_group,
        )
        return layer.unembed_out(attended.transpose(2, 1, 0, 3)).transpose(2, 0, 1, 3)

    def rowwise():
        outputs = []
        for i in range(rows):
            end = offset + i + 1
            embedded = layer.embed_q(core[:, :, i:i + 1])
            attended = package["_mla_fused_decode"](
                embedded, relative[:, :, i:i + 1], latent[:, :, :end], extra[:, :, :end], layer.scale,
            )
            outputs.append(layer.unembed_out(attended))
        return mx.concatenate(outputs, axis=2).transpose(0, 2, 1, 3)

    signature = heads, package["_MLA_FUSED_NWG"]

    def independent():
        return package["_verify_kernel_try"](
            "batched_long_mla", signature, lambda: batched(kernels), rowwise,
        )

    # A 64-token boundary may fall between pairs, but never within a pair.
    fits_pair = offset % 2 == 0 or offset // 64 == (offset + rows - 1) // 64
    if pair_rows and rows % 2 == 0 and fits_pair:
        attended = package["_verify_kernel_try"](
            "paired_long_mla", signature, lambda: batched((_paired_stage(), kernels[1]), 2), independent,
        )
    else:
        attended = independent()
    output = attended.reshape(1, rows, -1)
    if gate:
        output = output * mx.sigmoid(gate[0])
    return layer.o_proj(output) if output_projection is None else output_projection(layer.o_proj, output)
