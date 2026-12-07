"""Compute the rotary score with the original latent score for each verifier row."""
from functools import lru_cache, wraps

import mlx.core as mx

from adapters.verify_mla_batch import _plans


ROTARY = r"""
    simdgroup_matrix<float, 8, 8> pos(0.0f), ra, rb;
    const int col = tn * 8 + fn;
    for (int k = 0; k < 64; k += 8) {
        ra.thread_elements()[0] = float(bfloat16_t(float(rotary_q[row * 64 + k + fn]) * float(sc[0])));
        ra.thread_elements()[1] = float(bfloat16_t(float(rotary_q[row * 64 + k + fn + 1]) * float(sc[0])));
        rb.thread_elements()[0] = col < NN ? float(rotary_k[col * 64 + k + fm]) : 0.0f;
        rb.thread_elements()[1] = col + 1 < NN ? float(rotary_k[(col + 1) * 64 + k + fm]) : 0.0f;
        simdgroup_multiply_accumulate(pos, ra, rb, pos);
    }
    rotary_scores[lane * 2] = bfloat16_t(pos.thread_elements()[0]);
    rotary_scores[lane * 2 + 1] = bfloat16_t(pos.thread_elements()[1]);
"""


@lru_cache(maxsize=1)
def fused_kernel(source, header):
    prefix = r"""
    const uint query = threadgroup_position_in_grid.z;
    const auto* dims = plans + query * 6;
    const uint heads = geometry[0];
    const uint length = geometry[1];
    const device bfloat16_t* A = queries + query * heads * 512;
    const device bfloat16_t* rotary_q = relative + query * heads * 64;
    device bfloat16_t* out = result + query * heads * length;
"""
    source = source.replace("const int tiles_n = (NN + 7) / 8;", "const int tiles_n = (length + 7) / 8;")
    start = source.index("    simdgroup_matrix<float, 8, 8> Cm")
    end = source.index("    float c0, c1;")
    latent = source[start:end].replace("    const int row = tm * 8 + fm;\n","")
    expression = prefix + source[:start] + r"""
    const int row = tm * 8 + fm;
    threadgroup bfloat16_t rotary_scores[64];
    if (part < KPART) {
""" + latent + r"""
        part_buf[part * 64 + lane * 2] = Cm.thread_elements()[0];
        part_buf[part * 64 + lane * 2 + 1] = Cm.thread_elements()[1];
    } else {
""" + ROTARY + r"""
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (KPART == 1) {
        acc0 = part_buf[lane * 2];
        acc1 = part_buf[lane * 2 + 1];
    } else {
        for (int sub = 0; sub < KPART; ++sub) {
            acc0 += part_buf[sub * 64 + lane * 2];
            acc1 += part_buf[sub * 64 + lane * 2 + 1];
        }
    }
    const int col = tn * 8 + fn;
    if (col < length) {
        out[row * length + col] = col < NN
            ? bfloat16_t(float(bfloat16_t(acc0)) + float(rotary_scores[lane * 2])) : bfloat16_t(-INFINITY);
    }
    if (col + 1 < length) {
        out[row * length + col + 1] = col + 1 < NN
            ? bfloat16_t(float(bfloat16_t(acc1)) + float(rotary_scores[lane * 2 + 1])) : bfloat16_t(-INFINITY);
    }
"""
    return mx.fast.metal_kernel(
        name="raon_mla_rotary_scores", source=expression, header=header,
        input_names=["queries", "Bsrc", "sc", "relative", "rotary_k", "plans", "geometry"],
        output_names=["result"],
    )


def rotary_scores(g, absorbed, latent, relative, position, scalar, plan):
    rows, heads, _ = absorbed.shape
    length = latent.shape[2]
    parts, dims, shape = plan
    kernel = fused_kernel(g["_MMA_SRC_PIPE"], g["_MMA_HEADER"])
    columns = (length + 7) // 8
    groups = parts + 1
    out, = kernel(
        inputs=[absorbed, latent.reshape(length, 512), scalar, relative, position.reshape(length, 64), dims, shape],
        template=[("KPART", parts), ("KFIX", 512), ("NFIX", 0), ("SCALE_A", True), ("TRANS_B", True), ("UNR", 8)],
        grid=(32 * columns * (heads // 8), groups, rows), threadgroup=(32, groups, 1),
        output_shapes=[(rows, heads, length)], output_dtypes=[mx.bfloat16],
    )
    return out



def single_mla_forward(package, enabled):
    required = (
        "MLA", "KVCache", "_project", "_bound_cache_graph", "_decode_sdpa", "_exact_enabled",
        "_verify_kernel_try", "_mlx_gemm_plan", "_mlx_regular_bk", "_MMA_CONST", "_constant",
        "_MMA_HEADER", "_MMA_SRC_PIPE", "_mma_gemm", "_o_proj",
    )
    if any(name not in package for name in required):
        return None
    choose, block = package["_mlx_gemm_plan"], package["_mlx_regular_bk"]

    def bind(original):
        def single(layer, x, mask=None, cache=None, fold_scale=False):
            if (not enabled(layer) or x.shape[:2] != (1, 1) or x.dtype != mx.bfloat16 or mask is not None
                    or type(cache) is not package["KVCache"] or not isinstance(cache.offset, int)
                    or layer.latent_dim != 512 or layer.extra != 64 or layer.num_heads % 8
                    or not package["_exact_enabled"]()):
                return original(layer, x, mask, cache, fold_scale)
            length = cache.offset + 1
            if (not 2 <= length <= 2048 or (package.get("_MLA_FUSED_ON")
                    and length > package.get("_MLA_FUSED_MIN_L", 2048))):
                return original(layer, x, mask, cache, fold_scale)
            heads = layer.num_heads
            plan = _plans(choose, block, heads, (length,), True)
            position_plan = choose(heads, length, 64)
            if plan is None or plan[0] >= 32 or position_plan is None or position_plan[1] != 1:
                return original(layer, x, mask, cache, fold_scale)

            names = ("q_a_proj", "kv_a_proj_with_mqa", "g_proj") if layer.use_gate else ("q_a_proj", "kv_a_proj_with_mqa")
            qa, kva, *gate = package["_project"](layer, names, x)
            q = layer.q_b_proj(layer.q_a_layernorm(qa))
            core, relative = mx.split(q.reshape(1, 1, heads, layer.nope + layer.extra).transpose(0, 2, 1, 3),
                                      [layer.nope], axis=-1)
            latent, position = mx.split(kva, [512], axis=-1)
            latent, position = cache.update_and_fetch(layer.kv_a_layernorm(latent)[:, None], position[:, None])
            package["_bound_cache_graph"](cache, ("offset", "left_padding"))
            if getattr(cache, "_exp_kv", None) is not None:
                cache._exp_kv = None
            absorbed = layer.embed_q(core)

            def fused():
                scalar = package["_constant"](package["_MMA_CONST"], ("scale", layer.scale),
                                              lambda: mx.array([layer.scale], mx.bfloat16))
                logits = rotary_scores(package, absorbed.squeeze(2), latent, relative.squeeze(2), position, scalar, plan)
                p = mx.softmax(logits.reshape(heads, length), axis=-1, precise=True)
                out = package["_mma_gemm"](p, latent.reshape(length, 512), False, fix="N")
                return (p.reshape(1, heads, 1, length) @ latent) if out is None else out.reshape(1, heads, 1, 512)

            def baseline():
                bias = (relative * layer.scale) @ position.swapaxes(-1, -2)
                return package["_decode_sdpa"](absorbed, latent, latent, cache, layer.scale, bias)

            out = package["_verify_kernel_try"]("single_rotary_mla", (heads, plan[0]), fused, baseline)
            result = layer.unembed_out(out).transpose(0, 2, 1, 3).reshape(1, 1, -1)
            if gate:
                result = result * mx.sigmoid(gate[0])
            return package["_o_proj"](layer, result, fold_scale)

        return single

    return bind


def use_single_rotary_mla(generator, package):
    bind = single_mla_forward(package, lambda _: True)
    if bind is None:
        return
    cls, stream = package["MLA"], generator._stream

    @wraps(stream)
    def stream_with_rotary(*args, **kwargs):
        original = cls.__call__
        cls.__call__ = bind(original)
        try:
            yield from stream(*args, **kwargs)
        finally:
            cls.__call__ = original

    generator._stream = stream_with_rotary
