"""Prepare several RDA verification rows with the model's fused one-row arithmetic."""
from functools import lru_cache, wraps

import mlx.core as mx

from adapters.verify_rda_projection import setup_split_rda_projection


_EPILOGUE = r"""
constexpr uint Channels = 128;
const uint lane = thread_index_in_simdgroup;
const uint item = threadgroup_position_in_grid.x;
const uint row = item / Heads;
const uint head = item % Heads;
const uint start = lane * 4;
float v[4];
float squares = 0.f;
for (uint i = 0; i < 4; ++i) {
    v[i] = float(values[item * Channels + start + i]);
    squares += v[i] * v[i];
}
squares = simd_sum(squares);
const float inv = metal::precise::rsqrt(squares / Channels + epsilon[0]);
for (uint i = 0; i < 4; ++i) {
    const uint channel = head * Channels + start + i;
    const uint index = GateOffset + channel;
    // Preserve the original BF16 rounding before sigmoid.
    const float z = float(bfloat16_t(float(projected[row * ProjectionWidth + index]) * scale[index]));
    const float e = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
    const float s = z < 0.f ? e : 1.0f - e;
    const float normed = float(norm_weight[start + i]) * (v[i] * inv);
    gated[item * Channels + start + i] = bfloat16_t(normed * s);
}
"""


@lru_cache(maxsize=1)
def _epilogue():
    return mx.fast.metal_kernel(
        name="raon_verify_rda_output_epilogue",
        source=_EPILOGUE,
        input_names=["values", "projected", "scale", "norm_weight", "epsilon"],
        output_names=["gated"],
    )


def _fused_output(package, out, y, col, module, gate_offset):
    _, length, heads, _ = out.shape
    epsilon = package["cached_array"](module, "_verify_output_eps32",
                                      lambda: mx.array([module.eps], dtype=mx.float32))
    return _epilogue()(
        inputs=[out, y, col, module.o_norm.weight, epsilon],
        template=[("Heads", heads), ("GateOffset", gate_offset), ("ProjectionWidth", y.shape[-1])],
        grid=(length * heads * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[out.shape], output_dtypes=[out.dtype],
    )[0]


@lru_cache(maxsize=1)
def _kernel(source, header):
    begin = source.index("        for (int t = 0; t < KEEP; ++t)")
    end = source.index("        const float ys", begin)
    # Each threadgroup reads a different position of the same causal convolution.
    source = source[:begin] + r"""
        const int offsets[3] = {OQ, OK, OV};
        const int j = offsets[part] + h * D + d;
        // Keep the same causal inputs for the rollback and the final cache.
        signal_out[(b + KEEP) * 3 * P + c] = bfloat16_t(float(yq[b * NTOT + j]) * col[j]);
        if (b == 0) {
            for (int tap = 0; tap < KEEP; ++tap)
                signal_out[tap * 3 * P + c] = state[tap * 3 * P + c];
        }
        for (int tap = 0; tap < KS; ++tap) {
            const int step = int(b) + tap - KEEP;
            const float input = step < 0
                ? float(state[(KEEP + step) * 3 * P + c])
                : float(bfloat16_t(float(yq[step * NTOT + j]) * col[j]));
            acc += input * w32[c * KS + tap];
        }
""" + source[end:]
    return mx.fast.metal_kernel(
        name="raon_verify_rda_prep_emit_signal", source=source, header=header,
        input_names=["yq", "col", "state", "w32", "wfb", "sfb", "gfb", "dt32", "a_exp", "fp"],
        output_names=["q_out", "k_out", "v_out", "g_out", "beta_out", "signal_out"],
    )


def _forward(package, kernel, module, x, cache, fold_scale, merged, *,
             fold_output_scale=False, split_projection=None):
    weight, scales, biases, col, group_size, bits, mode, sizes = merged
    y = None
    if split_projection is not None and biases is None and (group_size, bits, mode) == (16, 4, "nvfp4"):
        y = split_projection(x, weight, scales)
    if y is None:
        y = mx.quantized_matmul(x, weight, scales, biases, transpose=True, group_size=group_size,
                                bits=bits, mode=mode)
    length = x.shape[1]
    heads, dim, conv = module.num_heads, module.head_dim, module.qkv_conv1d
    keep, width = conv.kernel_size - 1, heads * dim
    old_conv, old_state = cache.cache
    if old_conv is None:
        old_conv = mx.zeros((1, keep, 3 * width), dtype=x.dtype)
    if old_state is None:
        old_state = mx.zeros((1, heads, dim, dim), dtype=mx.float32)

    get = package["cached_array"]
    a_exp = get(module, "_a_exp", lambda: mx.exp(module.A_log.astype(mx.float32)))
    dt32 = get(module, "_dt32", lambda: module.dt_bias.astype(mx.float32).reshape(heads, dim))
    w32 = get(conv, "_w32", lambda: conv.weight.astype(mx.float32))
    fp = get(module, "_prep_fp", lambda: mx.array([dim**-0.5, module.lower_bound], mx.float32))
    fb = module.f_b_proj
    gfb = get(fb, "_gs64", lambda: mx.concatenate([
        fb["global_scale"].astype(mx.float32).reshape(1), mx.zeros((63,), mx.float32)
    ]))
    ok, ov, og, ofa, ob, od = sizes
    shape = (1, length, heads, dim)

    def prepare():
        return kernel(
            inputs=[y, col, old_conv, w32.reshape(-1), fb["weight"], fb["scales"], gfb, dt32.reshape(-1), a_exp, fp],
            template=[("HEAD_DIM", dim), ("N_HEADS", heads), ("KSIZE", conv.kernel_size), ("FA_K", 128),
                      ("NTOT", weight.shape[0]), ("OQ", 0), ("OK", ok), ("OV", ov), ("OFA", ofa), ("OB", ob), ("OD", od)],
            grid=(heads * dim, length, 1), threadgroup=(dim, 1, 1),
            output_shapes=[shape] * 4 + [(1, length, heads), (1, keep + length, 3 * width)],
            output_dtypes=[x.dtype] * 3 + [mx.float32, x.dtype, x.dtype],
        )

    signature = (length, heads, dim, conv.kernel_size, weight.shape[0])
    result = package["_verify_kernel_try"]("verify_rda_preparation", signature, prepare, lambda: None)
    if result is None:
        return None
    q, k, v, g, beta, signal = result
    # A rejected draft can restore its accepted convolution window from this signal.
    package["_STATE"].signals.append((signal, keep))
    next_conv = mx.contiguous(signal[:, -keep:, :])
    out, next_state = package["gated_delta_kernel"](q, k, v, g, beta, old_state, None)

    def separate_output():
        gate = package["_scale_cast"](y[..., og:ofa], col[og:ofa]).reshape(shape)
        return package["_rda_out"](out, module.o_norm.weight, gate, module.eps).astype(x.dtype)

    if (split_projection is not None and 2 <= length <= 8 and dim == 128
            and ofa - og == width and module.o_norm.weight.shape == (dim,)
            and out.dtype == y.dtype == mx.bfloat16):
        gated = package["_verify_kernel_try"](
            "verify_rda_output_epilogue", (length, heads, y.shape[-1], og, module.o_norm.weight.dtype),
            lambda: _fused_output(package, out, y, col, module, og), separate_output,
        )
    else:
        gated = separate_output()
    cache.cache = [next_conv, next_state]
    cache.advance(length)
    package["_bound_cache_graph"](cache, ("lengths", "left_padding"))
    out = gated.reshape(1, length, width)
    projection = module.o_proj
    if (fold_output_scale and fold_scale and length <= 24 and width == 5120
            and isinstance(projection, package["GlobalScaledLinear"])
            and projection["weight"].shape == (2560, 640)
            and projection["weight"].dtype == mx.uint32 and projection["scales"].dtype == mx.uint8):
        # The following mHC pass applies the scale after the product's BF16 rounding.
        if split_projection is not None:
            product = split_projection(out, projection["weight"], projection["scales"])
            if product is not None:
                factor = get(projection, "_gscale1", lambda: projection["global_scale"].astype(mx.float32).reshape(1))
                return product, factor
        return projection.unscaled(out)
    return package["_o_proj"](module, out, fold_scale)


def use_fused_verify_rda_preparation(generator, package, *, fold_output_scale=False):
    if "_rda_fold_source" not in package or not package["_exact_enabled"]():
        return
    cls, verify = package["RDA"], generator._verify
    header = package["_QMV_HEADER"] + package["_QMV16_HEADER"] + package["_MLX_ACT_HEADER"]
    kernel = _kernel(package["_rda_fold_source"](), header)
    split_projection = setup_split_rda_projection(package) if fold_output_scale else None

    @wraps(verify)
    def verify_with_preparation(*args, **kwargs):
        original = cls.__call__

        def forward(module, x, mask=None, cache=None, fold_scale=False):
            if (x.shape[0] == 1 and 2 <= x.shape[1] <= 32 and x.dtype == mx.bfloat16 and mask is None
                    and cache is not None and cache.lengths is None and not module.training
                    and module.head_dim == 128 and module.lower_bound is not None and module.qkv_conv1d.kernel_size == 4
                    and isinstance(module.f_b_proj, package["GlobalScaledLinear"])
                    and module.f_b_proj["weight"].shape[1] * 8 == 128):
                merged = package["_merged_decode"](module, package["_RDA_PARTS"])
                if merged is not None and merged[3] is not None:
                    result = _forward(package, kernel, module, x, cache, fold_scale, merged,
                                      fold_output_scale=fold_output_scale, split_projection=split_projection)
                    if result is not None:
                        return result
            return original(module, x, mask, cache, fold_scale)

        cls.__call__ = forward
        try:
            return verify(*args, **kwargs)
        finally:
            cls.__call__ = original

    generator._verify = verify_with_preparation
