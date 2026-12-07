"""Fuse the scaled SiTU input for dense experts during draft verification."""
from functools import lru_cache, wraps

import mlx.core as mx

from adapters.verify_grouped_activation import _tables


_SHARED_PROJECTION = r"""
const uint lane = thread_index_in_simdgroup;
const uint col = (threadgroup_position_in_grid.x * Groups + simdgroup_index_in_threadgroup) * Tile;
if (col >= Width) return;
const device uint8_t* packed = reinterpret_cast<const device uint8_t*>(weight) + col * 1280 + lane * 8;
const device uint8_t* factors = scales + col * 160 + lane;
const device bfloat16_t* rows = input + lane * 16;
float acc[Rows][Tile][2] = {};
for (uint j = 0; j < 2560; j += 512) {
    float deq[Tile][2][16];
    float sc[Tile][2];
    for (uint c = 0; c < Tile; ++c) {
        for (uint p = 0; p < 2; ++p) {
            const uint k = p * Width + c;
            deq_block<float,16,4>(packed + k * 1280 + j / 2, deq[c][p]);
            sc[c][p] = dequantize_scale<float,16>(factors[k * 160 + j / 16]);
        }
    }
    for (uint r = 0; r < Rows; ++r) {
        float x[16];
        load_vector<bfloat16_t,float,16>(rows + r * 2560 + j, x);
        for (uint c = 0; c < Tile; ++c)
            for (uint p = 0; p < 2; ++p)
                acc[r][c][p] += qdot_pre<float,16,4>(deq[c][p],x,sc[c][p]);
    }
}
for (uint r = 0; r < Rows; ++r) {
    for (uint c = 0; c < Tile; ++c) {
        const float gate = simd_sum(acc[r][c][0]), up = simd_sum(acc[r][c][1]);
        if (lane == 0) {
            const bfloat16_t g = bfloat16_t(float(bfloat16_t(gate)) * global_scale[col + c]);
            const bfloat16_t u = bfloat16_t(float(bfloat16_t(up)) * global_scale[Width + col + c]);
            output[r * Width + col + c] = bfloat16_t(gate_table[as_type<ushort>(g)] * up_table[as_type<ushort>(u)]);
        }
    }
}
"""


@lru_cache(maxsize=1)
def _shared_projection_kernel(header):
    return mx.fast.metal_kernel(
        name="raon_dense_shared_expert_epilogue", source=_SHARED_PROJECTION, header=header,
        input_names=["input", "weight", "scales", "global_scale", "gate_table", "up_table"],
        output_names=["output"],
    )


_SHARED_DOWN = r"""
const uint lane = thread_index_in_simdgroup;
const uint col = (threadgroup_position_in_grid.x * Groups + simdgroup_index_in_threadgroup) * Tile;
const device uint8_t* codes = reinterpret_cast<const device uint8_t*>(packed) + col * 544 + lane * 4;
const device uint8_t* factors = scales + col * 68 + lane / 2;
const device bfloat16_t* rows = input + lane * 8;
float sums[Rows][Tile] = {};
for (uint b = 0; b < 1088; b += 256) {
    if (b + 8 * lane >= 1088) break;
    float w[Tile][8], sc[Tile];
    for (uint c = 0; c < Tile; ++c) {
        deq_block<float,8,4>(codes + c * 544 + b / 2,w[c]);
        sc[c] = dequantize_scale<float,16>(factors[c * 68 + b / 16]);
    }
    for (uint r = 0; r < Rows; ++r) {
        float x[8];
        load_vector<bfloat16_t,float,8>(rows + r * 1088 + b,x);
        for (uint c = 0; c < Tile; ++c)
            sums[r][c] += qdot_pre<float,8,4>(w[c],x,sc[c]);
    }
}
const float scale = global_scale[0];
for (uint r = 0; r < Rows; ++r) {
    for (uint c = 0; c < Tile; ++c) {
        const float val = simd_sum(sums[r][c]);
        if (lane == 0)
            output[r * 2560 + col + c] = bfloat16_t(float(bfloat16_t(val)) * scale);
    }
}
"""


@lru_cache(maxsize=1)
def _shared_down_kernel(header):
    return mx.fast.metal_kernel(
        name="raon_shared_nvfp4_down_scale", source=_SHARED_DOWN, header=header,
        input_names=["input", "packed", "scales", "global_scale"], output_names=["output"],
    )


def _shared_down(kernel, module, hidden, rows):
    weight, scales, scale = module["weight"], module["scales"], module["global_scale"]
    result, = kernel(
        inputs=[hidden, weight, scales, scale.reshape(1)],
        template=[("Rows", rows), ("Groups", 4), ("Tile", 2)],
        grid=(32 * 1280, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(*hidden.shape[:-1], 2560)], output_dtypes=[hidden.dtype],
    )
    return result


def shared_projection_forward(package, enabled, min_rows, max_rows):
    """Keep scale rounding, gate/up projection, and SiTU in the same Metal dispatch."""
    required = ("MLP", "SiTU", "_merged_decode", "_MLX_QMV_SRC", "_MR_SRC", "_verify_kernel_try", "GlobalScaledLinear")
    if not all(name in package for name in required):
        return None
    header = "#define METAL_FUNC inline\n" + package["_MLX_QMV_SRC"] + package["_MR_SRC"]
    kernel = _shared_projection_kernel(header)
    down_kernel = _shared_down_kernel(header)

    def bind(original):
        def forward(module, x):
            rows, activation = x.size // x.shape[-1], module.activation
            if (not enabled(module) or not min_rows <= rows <= max_rows or module.training
                    or x.dtype != mx.bfloat16 or x.shape[-1] != 2560
                    or not isinstance(activation, package["SiTU"]) or activation.linear_beta is None
                    or "weight" not in module.gate_proj or module.gate_proj["weight"].shape != (1088, 320)):
                return original(module, x)
            merged = package["_merged_decode"](module, ("gate_proj", "up_proj"))
            if merged is None or merged[3] is None or merged[2] is not None or merged[4:7] != (16, 4, "nvfp4"):
                return original(module, x)
            w, s, _, col, _, _, _, _ = merged

            def product():
                tables = _tables(activation.beta, activation.linear_beta)
                hidden, = kernel(
                    inputs=[x, w, s, col, *tables],
                    template=[("Rows", rows), ("Width", 1088), ("Groups", 2), ("Tile", 1)],
                    grid=(32 * 1088, 1, 1), threadgroup=(64, 1, 1),
                    output_shapes=[(*x.shape[:-1], 1088)], output_dtypes=[x.dtype],
                )
                down = module.down_proj
                if (isinstance(down, package["GlobalScaledLinear"])
                        and down["weight"].shape == (2560, 136) and down["scales"].shape == (2560, 68)
                        and mx.default_device() == mx.gpu):
                    return package["_verify_kernel_try"](
                        "shared_down_scale", (rows, x.dtype),
                        lambda: _shared_down(down_kernel, down, hidden, rows), lambda: down(hidden),
                    )
                return down(hidden)

            return package["_verify_kernel_try"](
                "shared_projection_epilogue", (rows, x.dtype), product, lambda: original(module, x),
            )

        return forward

    return bind


def use_shared_projection_epilogue(generator, package):
    bind = shared_projection_forward(package, lambda _: True, 2, 24)
    if bind is None:
        return
    layer, verify = package["MLP"], generator._verify

    @wraps(verify)
    def with_epilogue(*args, **kwargs):
        original = layer.__call__
        layer.__call__ = bind(original)
        try:
            return verify(*args, **kwargs)
        finally:
            layer.__call__ = original

    generator._verify = with_epilogue
