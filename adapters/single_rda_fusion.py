"""Fuse one-row RDA preparation and state update without changing reductions."""
from functools import lru_cache, wraps
import re

import mlx.core as mx


def substitute(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


@lru_cache(maxsize=1)
def kernel(preparation, recurrence, header):
    # One head per group. The first 128 lanes run preparation. All lanes
    # participate in the barriers and then reuse those prepared values.
    pro, body = preparation().split("    const uint b = threadgroup_position_in_grid.y;")
    pro = pro.replace("(int)threadgroup_position_in_grid.y * NTOT + ", "")
    pro = substitute(pro, "thread_position_in_threadgroup.x;", "lane_in_head;")
    pro = substitute(pro, "        const uint hh = threadgroup_position_in_grid.x, bb = threadgroup_position_in_grid.y;",
                     "        const uint hh = threadgroup_position_in_grid.z;")
    pro = substitute(pro, "    {\n        const uint dd", "    if (lane_in_head < HEAD_DIM) {\n        const uint dd")
    body = "    const uint b = 0;" + body
    body = substitute(body, "threadgroup_position_in_grid.x", "threadgroup_position_in_grid.z")
    body = substitute(body, "thread_position_in_threadgroup.x", "lane_in_head")
    body = substitute(body, "    float outv[3];", """    float outv[3];
    threadgroup float sq[2][HEAD_DIM];
    threadgroup float tot[2];
    if (d < HEAD_DIM) {""")
    body = substitute(body, "    threadgroup float sq[2][HEAD_DIM];\n    threadgroup float tot[2];\n    sq[0]", "    sq[0]")
    body = substitute(body, "    sq[1][d] = outv[1] * outv[1];", "    sq[1][d] = outv[1] * outv[1];\n    }")
    body = substitute(body, "    const float qs = tot[0], ks = tot[1];", "    if (d < HEAD_DIM) {\n    const float qs = tot[0], ks = tot[1];")
    body = re.sub(r"\bstate\[", "old_conv[", body)
    body = body.replace("new_state[", "conv_state[")
    body = body.replace("q_out[o]", "prepared_q[d]").replace("k_out[o]", "prepared_k[d]")
    body = body.replace("v_out[o]", "prepared_v[d]").replace("g_out[o]", "prepared_g[d]")
    body = body.replace("beta_out[b * NH + h]", "prepared_beta[0]")
    body += "\n    }\n"
    recurrence = substitute(
        recurrence, "    auto hk_idx = hv_idx / (Hv / Hk);\n", "",
    )
    recurrence = substitute(
        recurrence,
        """    auto q_ = q + b_idx * Hk * Dk + hk_idx * Dk;
    auto k_ = k + b_idx * Hk * Dk + hk_idx * Dk;
    auto v_ = v + b_idx * Hv * Dv + hv_idx * Dv;
    auto g_ = g + (b_idx * Hv + hv_idx) * Dk;
    const float bt = beta[b_idx * Hv + hv_idx];""",
        """    auto q_ = prepared_q;
    auto k_ = prepared_k;
    auto v_ = prepared_v;
    auto g_ = prepared_g;
    const float bt = prepared_beta[0];""",
    )
    recurrence = substitute(recurrence, "      auto gate_ = gate + (b_idx * Hv + hv_idx) * Dv;\n", "")
    recurrence = substitute(recurrence, "          const float z = static_cast<float>(gate_[h]);",
                            "          const float z = XCAST(OG + hv_idx * Dv + h);")
    declarations = r"""
    const uint lane_in_head = thread_position_in_threadgroup.y * 32 + thread_position_in_threadgroup.x;
    threadgroup bfloat16_t prepared_q[HEAD_DIM], prepared_k[HEAD_DIM], prepared_v[HEAD_DIM];
    threadgroup float prepared_g[HEAD_DIM];
    threadgroup bfloat16_t prepared_beta[1];
"""
    return mx.fast.metal_kernel(
        name="raon_rda_single_shared_prep_state",
        input_names=["yq", "col", "old_conv", "w32", "wfb", "sfb", "gfb", "dt32", "a_exp", "fp",
                     "state_in", "norm_w", "eps"],
        output_names=["gated", "conv_state", "state_out"],
        source=declarations + pro + "\n{\n" + body + "\n}\n"
               + "threadgroup_barrier(mem_flags::mem_threadgroup);\n" + recurrence,
        header=header,
    )


def eligible(g, module, x, state_cache):
    return (x.shape[:2] == (1, 1) and x.dtype == mx.bfloat16 and module.head_dim == 128
            and module.qkv_conv1d.kernel_size == 4 and state_cache is not None
            and isinstance(module.f_b_proj, g["GlobalScaledLinear"])
            and module.f_b_proj["weight"].shape[1] * 8 == 128)


def product(g, module, x, state_cache):
    merged = g["_merged_decode"](module, g["_RDA_PARTS"])
    if merged is None or merged[3] is None:
        return None
    w, sc, bq, col, gs, bits, mode, sizes = merged
    num_heads, dim, conv = module.num_heads, module.head_dim, module.qkv_conv1d
    rows = 8
    ntot = w.shape[0]
    oq, ok, ov, og, ofa, ob, od = ([0] + list(sizes))[:7]
    projected = mx.quantized_matmul(x, w, sc, bq, transpose=True, group_size=gs, bits=bits, mode=mode)
    old_conv, state = state_cache.cache
    if old_conv is None:
        old_conv = mx.zeros((1, conv.kernel_size - 1, 3 * num_heads * dim), dtype=x.dtype)
    if state is None:
        state = mx.zeros((1, num_heads, dim, dim), dtype=mx.float32)

    cached = g["cached_array"]
    a_exp = cached(module, "_a_exp", lambda: mx.exp(module.A_log.astype(mx.float32)))
    dt32 = cached(module, "_dt32", lambda: module.dt_bias.astype(mx.float32).reshape(num_heads, dim))
    w32 = cached(conv, "_w32", lambda: conv.weight.astype(mx.float32))
    fp = cached(module, "_prep_fp", lambda: mx.array([dim**-0.5, module.lower_bound], mx.float32))
    fb = module.f_b_proj
    fb_scale = cached(fb, "_gs64", lambda: mx.concatenate([
        fb["global_scale"].astype(mx.float32).reshape(1), mx.zeros((63,), mx.float32),
    ]))
    norm = cached(module, "_norm_w32", lambda: module.o_norm.weight.astype(mx.float32))
    eps = cached(module, "_eps32", lambda: mx.array([module.eps], mx.float32))

    return kernel(g["_rda_fold_source"], g["_RDA_OUT_SRC"], g["_QMV_HEADER"] + g["_QMV16_HEADER"]
                  + g["_MLX_ACT_HEADER"])(
        inputs=[projected, col, old_conv, w32.reshape(-1), fb["weight"], fb["scales"], fb_scale,
                dt32.reshape(-1), a_exp, fp, state, norm, eps],
        template=[("HEAD_DIM", dim), ("N_HEADS", num_heads), ("KSIZE", conv.kernel_size), ("FA_K", 128),
                  ("NTOT", ntot), ("OQ", oq), ("OK", ok), ("OV", ov), ("OG", og), ("OFA", ofa), ("OB", ob), ("OD", od),
                  ("InT", x.dtype), ("StT", state.dtype), ("Dk", dim), ("Dv", dim), ("Hv", num_heads), ("ROWS", rows)],
        grid=(32, dim // rows, num_heads), threadgroup=(32, dim // rows, 1),
        output_shapes=[(1, 1, num_heads, dim), old_conv.shape, state.shape],
        output_dtypes=[mx.bfloat16, old_conv.dtype, state.dtype],
    )


def single_rda_forward(package, enabled):
    required = (
        "_rda_fold_decode", "_rda_fold_source", "_RDA_OUT_SRC", "_QMV_HEADER", "_QMV16_HEADER",
        "_MLX_ACT_HEADER", "_merged_decode", "_RDA_PARTS", "_exact_try", "cached_array", "GlobalScaledLinear",
    )
    if any(name not in package for name in required):
        return None

    def bind(original):
        def folded(module, x, cache):
            if not enabled(module) or not eligible(package, module, x, cache):
                return original(module, x, cache)
            return package["_exact_try"](
                "single_rda_prep_and_state",
                lambda: product(package, module, x, cache),
                lambda: original(module, x, cache),
            )

        return folded

    return bind


def use_fused_single_rda(generator, package):
    bind = single_rda_forward(package, lambda _: True)
    if bind is None:
        return
    stream = generator._stream

    @wraps(stream)
    def stream_with_fused_rda(*args, **kwargs):
        original = package["_rda_fold_decode"]
        package["_rda_fold_decode"] = bind(original)
        try:
            yield from stream(*args, **kwargs)
        finally:
            package["_rda_fold_decode"] = original

    generator._stream = stream_with_fused_rda
