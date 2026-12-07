"""Batch the two score and value products while retaining each MLA row's exact GEMM plan."""
from functools import lru_cache, wraps

import mlx.core as mx

from adapters.verify_mla_long import eligible as long_eligible, prepare as prepare_long, verify as verify_long
from adapters.verify_rda_projection import setup_mla_output_projection


@lru_cache(maxsize=4)
def _kernel(source, header, for_scores):
    prefix = """
    const uint qr = threadgroup_position_in_grid.z;
    const device int* dims = dimensions + qr * 6;
    const uint heads = shape[0];
    const uint length = shape[1];
    const uint input_cols = SCORE ? 512 : length;
    const uint output_cols = SCORE ? length : 512;
    const device bfloat16_t* A = inputs + qr * heads * input_cols;
    const device bfloat16_t* mask = masks + qr * heads * length;
    device bfloat16_t* out = result + qr * heads * output_cols;
"""
    source = source.replace("const short2 c = raon_frag_coord(lane);",
                            "if (tm * 8 >= heads) return;\n    const short2 c = raon_frag_coord(lane);")
    source = source.replace("A[row * KK +", "A[row * input_cols +")
    source = source.replace("out[row * NN +", "out[row * output_cols +")
    source = source.replace("mask[row * NN +", "mask[row * length +")
    if for_scores:
        source = source.replace("const int tiles_n = (NN + 7) / 8;",
                                "const int tiles_n = (output_cols + 7) / 8;")
        source = source.replace(
            "const int col = tn * 8 + fn;",
            """const int col = tn * 8 + fn;
    if (col >= NN && col < output_cols) out[row * output_cols + col] = bfloat16_t(-INFINITY);
    if (col + 1 >= NN && col + 1 < output_cols) out[row * output_cols + col + 1] = bfloat16_t(-INFINITY);""",
        )
    return mx.fast.metal_kernel(
        name="raon_mla_batched_exact_scores" if for_scores else "raon_mla_batched_exact_values",
        source=prefix + source, header=header,
        input_names=["inputs", "Bsrc", "sc", "masks", "dimensions", "shape"], output_names=["result"],
    )


@lru_cache(maxsize=256)
def _plans(select, regular_block, heads, lengths, for_scores):
    dimensions = []
    parts = None
    for length in lengths:
        n, k = (length, 512) if for_scores else (512, length)
        plan = select(heads, n, k)
        if plan is None or (parts is not None and plan[1] != parts):
            return None
        _, parts, split = plan
        block = 16 if parts > 1 else regular_block(for_scores, heads, n, k)
        dimensions.append((heads, n, k, split, (k // block) * block, block))
    return parts, mx.array(dimensions, dtype=mx.int32), mx.array([heads, lengths[-1]], dtype=mx.uint32)


def _multiply(package, values, latent, mask, scale, plans, for_scores):
    rows, heads, _ = values.shape
    length = latent.shape[2]
    parts, dims, shape = plans
    columns = length if for_scores else 512
    tiles = (heads // 8) * ((columns + 7) // 8)
    source = package["_MMA_SRC_PIPE"] if for_scores else package["_MMA_SRC"]
    output, = _kernel(source, package["_MMA_HEADER"], for_scores)(
        inputs=[values, latent.reshape(length, 512), scale, mask, dims, shape],
        template=[("SCORE", for_scores), ("KPART", parts), ("KFIX", 512 if for_scores else 0),
                  ("NFIX", 0 if for_scores else 512), ("SCALE_A", for_scores), ("TRANS_B", for_scores),
                  ("ADD_MASK", for_scores), ("UNR", 8)],
        grid=(32 * tiles, parts, rows), threadgroup=(32, parts, 1),
        output_shapes=[(rows, heads, columns)], output_dtypes=[mx.bfloat16],
    )
    return output


def _baseline_attention(layer, core, relative, latent, position, cache, offset, decode):
    outputs = []
    for row in range(core.shape[2]):
        stop = offset + row + 1
        q = layer.embed_q(core[:, :, row:row + 1])
        rotary = relative[:, :, row:row + 1]
        prefix = latent[..., :stop, :]
        bias = (rotary * layer.scale) @ position[..., :stop, :].swapaxes(-1, -2)
        result = decode(q, prefix, prefix, cache, layer.scale, bias)
        outputs.append(layer.unembed_out(result))
    return mx.concatenate(outputs, axis=2)


def use_batched_verify_mla(generator, package, *, fuse_rotary=False, fuse_value=False, pair_long_rows=False):
    required = ("MLA", "KVCache", "_STATE", "_exact_enabled", "_EXACT", "_MMA_SRC", "_MMA_SRC_PIPE", "_MMA_HEADER",
                "_mlx_gemm_plan", "_mlx_regular_bk", "_MMA_CONST", "_constant", "_project",
                "_bound_cache_graph", "_decode_sdpa", "_verify_kernel_try")
    if any(name not in package for name in required):
        return
    if fuse_rotary:
        from adapters.mla_rotary_score import rotary_scores
    if fuse_value:
        from adapters.verify_mla_value import fused_value
    long_kernels = prepare_long(package) if fuse_value else None
    output_projection = setup_mla_output_projection(package)
    cls, verify = package["MLA"], generator._verify
    select, regular_block = package["_mlx_gemm_plan"], package["_mlx_regular_bk"]
    project, bound_cache, decode = package["_project"], package["_bound_cache_graph"], package["_decode_sdpa"]

    @wraps(verify)
    def verify_with_mla(*args, **kwargs):
        original = cls.__call__

        def batched(layer, x, mask=None, cache=None, fold_scale=False):
            if long_kernels is not None and long_eligible(package, layer, x, cache):
                return verify_long(package, long_kernels, layer, x, cache, pair_rows=pair_long_rows,
                                   output_projection=output_projection)
            batch, rows, _ = x.shape
            if (not package["_STATE"].verify or batch != 1 or not 2 <= rows <= 24 or x.dtype != mx.bfloat16
                    or type(cache) is not package["KVCache"] or not isinstance(cache.offset, int)
                    or layer.latent_dim != 512 or layer.extra != 64 or layer.num_heads % 8
                    or not package["_exact_enabled"]() or package["_EXACT"].get("mla_attention") is not True
                    or cache.offset + rows > min(2048, package.get("_MLA_FUSED_MIN_L", 2048))):
                return original(layer, x, mask, cache, fold_scale)

            offset, heads = cache.offset, layer.num_heads
            lengths = tuple(offset + row + 1 for row in range(rows))
            scores = _plans(select, regular_block, heads, lengths, True)
            values = _plans(select, regular_block, heads, lengths, False)
            if scores is None or values is None:
                return original(layer, x, mask, cache, fold_scale)

            rotary = fuse_rotary and scores[0] < 32 and lengths[0] > 1
            names = ("q_a_proj", "kv_a_proj_with_mqa", "g_proj") if layer.use_gate else ("q_a_proj", "kv_a_proj_with_mqa")
            qa, kva, *gate = project(layer, names, x)
            q = layer.q_b_proj(layer.q_a_layernorm(qa))
            q = q.reshape(batch, rows, heads, layer.nope + layer.extra).transpose(0, 2, 1, 3)
            core, relative = mx.split(q, [layer.nope], axis=-1)
            latent, position = mx.split(kva, [layer.latent_dim], axis=-1)
            latent, position = cache.update_and_fetch(layer.kv_a_layernorm(latent)[:, None], position[:, None])
            bound_cache(cache, ("offset", "left_padding"))

            def batched_attention():
                absorbed = layer.embed_q(core.transpose(2, 1, 0, 3)).squeeze(2)
                scalar = package["_constant"](package["_MMA_CONST"], ("scale", layer.scale),
                                              lambda: mx.array([layer.scale], mx.bfloat16))
                if rotary:
                    queries = relative.transpose(2, 1, 0, 3).squeeze(2)
                    logits = rotary_scores(package, absorbed, latent, queries, position, scalar, scores)
                    bias = latent  # the value product does not read its mask
                else:
                    bias = (relative.transpose(2, 1, 0, 3) * layer.scale) @ position.swapaxes(-1, -2)
                    logits = _multiply(package, absorbed, latent, bias, scalar, scores, True)
                # Invalid keys have negative infinity logits. Their zero probabilities
                # are outside each row's value product, which still uses its own K.
                def separate_value():
                    p = mx.softmax(logits, axis=-1, precise=True)
                    return _multiply(package, p, latent, bias, scalar, values, False)

                if fuse_value and values[0] == 1 and 2 <= latent.shape[2] <= 512:
                    result = package["_verify_kernel_try"](
                        "fused_verify_mla_value", (heads, (latent.shape[2] + 127) // 128),
                        lambda: fused_value(package, logits, latent, values), separate_value,
                    )
                else:
                    result = separate_value()
                return layer.unembed_out(result[:, :, None, :]).transpose(2, 1, 0, 3)

            # Reuse the cache update if the new kernels fail to compile.
            attended = package["_verify_kernel_try"](
                "batched_rotary_mla" if rotary else "batched_exact_mla",
                (heads, scores[0], values[0]), batched_attention,
                lambda: _baseline_attention(layer, core, relative, latent, position, cache, offset, decode),
            )
            result = attended.transpose(0, 2, 1, 3).reshape(batch, rows, -1)
            if gate:
                result = result * mx.sigmoid(gate[0])
            return layer.o_proj(result) if output_projection is None else output_projection(layer.o_proj, result)

        cls.__call__ = batched
        try:
            return verify(*args, **kwargs)
        finally:
            cls.__call__ = original

    generator._verify = verify_with_mla
