"""Split NVFP4 RDA projections across GPU SIMD groups without changing their reductions."""
from functools import lru_cache

import mlx.core as mx


_OUTPUT_GROUPS = {2: 5, 3: 5, 5: 8, 6: 8, 7: 8, 8: 8, 9: 8, 10: 8, 11: 8, 12: 8}

_SOURCE = r"""
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.y * Columns;
constexpr uint Block = 512;
constexpr uint Blocks = Inputs / Block;
// Store each scaled partial before summing blocks in the original order.
static_assert(Columns == 2, "paired projection columns");
threadgroup float2 inner[Blocks][Rows][32];
for (uint b = group; b < Blocks; b += Groups) {
    const uint block = b * Block;
    float weights[Columns][16];
    float scale[Columns];
    for (uint c = 0; c < Columns; ++c) {
        const uint col = first + c;
        const device uint8_t* part = reinterpret_cast<const device uint8_t*>(codes)
            + col * (Inputs / 2) + block / 2 + lane * 8;
        deq_block<float, 16, 4>(part, weights[c]);
        scale[c] = dequantize_scale<float, 16>(scales[col * (Inputs / 16) + block / 16 + lane]);
    }
    for (uint r = 0; r < Rows; ++r) {
        float values[16];
        load_vector<bfloat16_t, float, 16>(x + r * Inputs + block + lane * 16, values);
        inner[b][r][lane] = float2(
            scale[0] * qdot_pre<float, 16, 4>(weights[0], values, 1.0f),
            scale[1] * qdot_pre<float, 16, 4>(weights[1], values, 1.0f));
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = group; r < Rows; r += Groups) {
    float2 sum(0.0f);
    #pragma unroll
    for (uint b = 0; b < Blocks; ++b)
        sum += inner[b][r][lane];
    const float left = simd_sum(sum.x);
    const float right = simd_sum(sum.y);
    if (lane == 0) {
        out[r * Outputs + first] = bfloat16_t(left);
        out[r * Outputs + first + 1] = bfloat16_t(right);
    }
}
"""

_FOUR_COLUMN_SOURCE = r"""
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.y * Columns;
constexpr uint Block = 512;
constexpr uint Blocks = Inputs / Block;
static_assert(Columns == 4, "four projection columns");
threadgroup float4 inner[Blocks][Rows][32];
for (uint b = group; b < Blocks; b += Groups) {
    const uint block = b * Block;
    float scale[Columns];
    float weights[Columns][16];
    #pragma unroll
    for (uint c = 0; c < Columns; ++c) {
        const uint col = first + c;
        const device uint8_t* part = reinterpret_cast<const device uint8_t*>(codes)
            + col * (Inputs / 2) + block / 2 + lane * 8;
        deq_block<float, 16, 4>(part, weights[c]);
        scale[c] = dequantize_scale<float, 16>(scales[col * (Inputs / 16) + block / 16 + lane]);
    }
    for (uint r = 0; r < Rows; ++r) {
        float values[16];
        load_vector<bfloat16_t, float, 16>(x + r * Inputs + block + lane * 16, values);
        float4 sum(0.0f);
        #pragma unroll
        for (uint j = 0; j < 16; j += 4) {
            const float4 v0(weights[0][j], weights[1][j], weights[2][j], weights[3][j]);
            const float4 v1(weights[0][j + 1], weights[1][j + 1], weights[2][j + 1], weights[3][j + 1]);
            const float4 v2(weights[0][j + 2], weights[1][j + 2], weights[2][j + 2], weights[3][j + 2]);
            const float4 v3(weights[0][j + 3], weights[1][j + 3], weights[2][j + 3], weights[3][j + 3]);
            sum += (values[j] * v0 + values[j + 1] * v1 + values[j + 2] * v2 + values[j + 3] * v3);
        }
        inner[b][r][lane] = sum * float4(scale[0], scale[1], scale[2], scale[3]);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = group; r < Rows; r += Groups) {
    float4 sum(0.0f);
    #pragma unroll
    for (uint b = 0; b < Blocks; ++b)
        sum += inner[b][r][lane];
    const float4 reduced(simd_sum(sum.x), simd_sum(sum.y), simd_sum(sum.z), simd_sum(sum.w));
    if (lane == 0) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            out[r * Outputs + first + j] = bfloat16_t(reduced[j]);
    }
}
"""


@lru_cache(maxsize=2)
def _kernel(header, columns):
    return mx.fast.metal_kernel(
        name="raon_rda_split_projection_four" if columns == 4 else "raon_rda_split_projection",
        source=_FOUR_COLUMN_SOURCE if columns == 4 else _SOURCE,
        header=header,
        input_names=["x", "codes", "scales"], output_names=["out"],
    )


def _tiled_source(source):
    # The wide variants bound scratch by tiling only the row dimension.
    origin = "constexpr uint Block = 512;"
    source = source.replace(
        origin,
        "const uint row_base = threadgroup_position_in_grid.z * TileRows;\n"
        "const uint live = min(uint(TileRows), uint(Rows) - row_base);\n" + origin,
    )
    return (source.replace("[Blocks][Rows][32]", "[Blocks][TileRows][32]")
            .replace("r < Rows", "r < live")
            .replace("x + r * Inputs", "x + (row_base + r) * Inputs")
            .replace("out[r * Outputs", "out[(row_base + r) * Outputs"))


def _streamed_source(source):
    # Keep one input block's dequantized weights in each SIMD group while
    # recycling the threadgroup partial sums for the next tile of rows.
    block_loop = "for (uint b = group; b < Blocks; b += Groups) {"
    row_loop = "    for (uint r = 0; r < live; ++r) {"
    reduction = "}\nthreadgroup_barrier(mem_flags::mem_threadgroup);"
    start = source.index(block_loop)
    first_row = source.index(row_loop, start)
    end = source.index(reduction, first_row)
    preamble = source[:start].replace(
        "const uint row_base = threadgroup_position_in_grid.z * TileRows;\n"
        "const uint live = min(uint(TileRows), uint(Rows) - row_base);\n", "",
    )
    weights = source[start + len(block_loop):first_row]
    projection = source[first_row:end]
    output = source[end+2:]
    return (preamble + "\nconst uint b = group;" + weights
            + "\nfor (uint row_base = 0; row_base < Rows; row_base += TileRows) {\n"
            + "    const uint live = min(uint(TileRows), uint(Rows) - row_base);\n"
            + projection + output
            + "    if (row_base + TileRows < Rows) threadgroup_barrier(mem_flags::mem_threadgroup);\n}\n")


@lru_cache(maxsize=4)
def _wide_kernel(header, columns, streamed):
    source = _FOUR_COLUMN_SOURCE if columns == 4 else _SOURCE
    source = _tiled_source(source)
    name = "raon_rda_split_projection_four" if columns == 4 else "raon_rda_split_projection"
    if streamed:
        source = _streamed_source(source)
    name += "_streamed" if streamed else "_tiled"
    return mx.fast.metal_kernel(
        name=name, source=source, header=header,
        input_names=["x", "codes", "scales"], output_names=["out"],
    )


def setup_split_rda_projection(package):
    """Select a verified Metal tile for the model projection shape."""
    required = ("_MLX_QMV_SRC", "_MR_SRC", "_verify_kernel_try")
    if mx.default_device() != mx.gpu or any(k not in package for k in required):
        return None

    header = "#define METAL_FUNC inline\n" + package["_MLX_QMV_SRC"] + package["_MR_SRC"]

    def project(x, weight, scales):
        rows, inputs = x.shape[1:]
        outputs = weight.shape[0]
        input_projection = (inputs, outputs) == (2560, 20688)
        if input_projection:
            groups = 5 if 2 <= rows <= 24 else None
        elif (inputs, outputs) == (5120, 2560):
            groups = 8 if 12 < rows <= 24 else _OUTPUT_GROUPS.get(rows)
        else:
            return None
        if (groups is None or x.dtype != mx.bfloat16 or weight.dtype != mx.uint32
                or scales.dtype != mx.uint8 or weight.shape != (outputs, inputs // 8)
                or scales.shape != (outputs, inputs // 16)):
            return None

        columns = 4 if input_projection and 4 <= rows <= 12 else 2
        # Keep the ordered block partials within Metal's 32 KiB threadgroup memory.
        tile_rows = rows if input_projection else min(rows, 12)
        streamed = 17 <= rows <= 24
        if streamed:
            columns = 4 if input_projection else 2
            groups = inputs // 512
            tile_rows = 12

        def run():
            template = [("Rows", rows), ("Inputs", inputs), ("Outputs", outputs),
                        ("Columns", columns), ("Groups", groups)]
            if rows <= 12:
                kernel = _kernel(header, columns)
                row_groups = 1
            else:
                kernel = _wide_kernel(header, columns, streamed)
                template.append(("TileRows", tile_rows))
                row_groups = 1 if streamed else (rows + tile_rows - 1) // tile_rows
            return kernel(
                inputs=[x, weight, scales], template=template,
                grid=(32, groups * outputs // columns, row_groups),
                threadgroup=(32, groups, 1),
                output_shapes=[(1, rows, outputs)], output_dtypes=[mx.bfloat16],
            )[0]

        return package["_verify_kernel_try"](
            "verify_rda_streamed_projection" if streamed else "verify_rda_split_projection",
            (rows, inputs, outputs, groups, columns), run, lambda: None,
        )

    return project


@lru_cache(maxsize=1)
def _scaled_projection_kernel(header):
    source = _SOURCE.replace(
        "bfloat16_t(left);", "bfloat16_t(float(bfloat16_t(left)) * global_scale[0]);",
    ).replace(
        "bfloat16_t(right);", "bfloat16_t(float(bfloat16_t(right)) * global_scale[0]);",
    )
    return mx.fast.metal_kernel(
        name="raon_verify_mla_output_projection", source=source, header=header,
        input_names=["x", "codes", "scales", "global_scale"], output_names=["out"],
    )


def setup_mla_output_projection(package):
    linear = package.get("GlobalScaledLinear")
    required = ("_MLX_QMV_SRC", "_MR_SRC", "_verify_kernel_try")
    if linear is None or mx.default_device() != mx.gpu or any(k not in package for k in required):
        return None
    kernel = _scaled_projection_kernel("#define METAL_FUNC inline\n" + package["_MLX_QMV_SRC"] + package["_MR_SRC"])

    def project(module, x):
        rows = x.shape[1]
        if (not isinstance(module, linear) or not 2 <= rows <= 8 or x.shape != (1, rows, 5120)
                or x.dtype != mx.bfloat16 or module["weight"].shape != (2560, 640)
                or module["weight"].dtype != mx.uint32 or module["scales"].shape != (2560, 320)
                or module["scales"].dtype != mx.uint8
                or module["global_scale"].size != 1 or module["global_scale"].dtype != mx.float32):
            return module(x)

        def run():
            # Scale the product only after the original BF16 rounding.
            return kernel(
                inputs=[x, module["weight"], module["scales"], module["global_scale"].reshape(1)],
                template=[("Rows", rows), ("Inputs", 5120), ("Outputs", 2560), ("Columns", 2), ("Groups", 10)],
                grid=(32, 10 * 2560 // 2, 1), threadgroup=(32, 10, 1),
                output_shapes=[(1, rows, 2560)], output_dtypes=[mx.bfloat16],
            )[0]

        return package["_verify_kernel_try"]("verify_mla_output_projection", rows, run, lambda: module(x))

    return project
