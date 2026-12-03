"""Keep mHC gating within one SIMD group before the existing row normalization."""
from hashlib import sha256
from types import CellType, FunctionType

import mlx.core as mx

# The replacement preserves the normalization epilogue of this package kernel verbatim.
_PASS2_SOURCE = "07358cf23084577c549afd16a319b421291a83c3973083ace142085fc51a15f9"
_GATING = r"""
    threadgroup float pre[4];
    threadgroup float local_sums[32];
    threadgroup float local_inv[1];
    const uint lane = tid % 32;
    const uint sg = tid / 32;
    if (sg == 0) {
        float t = 0.0f;
        if (lane <= (uint)K) {
            for (int b = 0; b < NBLK; ++b) t += partial[(row * NBLK + b) * (K + 1) + lane];
        }
        const float inv_t = metal::rsqrt(simd_shuffle(t, K) / (float)D + prm[0]);
        const float z = (float)(bfloat16_t)t * inv_t;
        const float c = prm[12] * z + prm[13 + metal::clamp((int)lane - 8, 0, 8)];
        if (lane < 4) pre[lane] = 1.0f / (1.0f + metal::exp(-(prm[2] * z + prm[3 + lane])));
        if (lane >= 4 && lane < 8) {
            const uint i = lane - 4;
            post_out[row * 4 + i] = prm[1] / (1.0f + metal::exp(-(prm[7] * z + prm[8 + i])));
        }
        const int i = (lane % 16) / 4, j = lane % 4;
        float e = 0.0f;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                e += prm[23 + i * 3 + a] * simd_shuffle(c, 8 + a * 3 + b) * prm[23 + j * 3 + b];
        const float bound = -e / prm[35 + lane % 16];
        const float rho = metal::max(0.0f, simd_max(bound));
        if (lane < 16) {
            const float g = prm[22];
            res_out[row * 16 + lane] = (1.0f - g) * (i == j ? 1.0f : 0.0f) +
                g * (prm[35 + lane] + e / (1.0f + rho));
        }
        local_sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""


def bind_simd_mhc_norm(package):
    original = package["fused_mhc_norm"]
    if mx.default_device() != mx.gpu or mx.device_info().get("device_name") != "Apple M4 Max":
        return original
    if not isinstance(original, FunctionType):
        return original

    # DFlash2 wraps mHC to capture the streams used by the draft. Keep that wrapper intact.
    norm = original
    wrapped = "fmn" in original.__code__.co_freevars
    if wrapped:
        index = original.__code__.co_freevars.index("fmn")
        norm = original.__closure__[index].cell_contents
    if not isinstance(norm, FunctionType) or "decode_kernel" not in norm.__code__.co_names:
        return original
    source = norm.__globals__.get("_FUSED_SRC2_NORM")
    if not isinstance(source, str) or sha256(source.encode()).hexdigest() != _PASS2_SOURCE:
        return original

    start = source.index("    threadgroup float tail")
    end = source.index("    float xs[4];")
    epilogue = source[end:].replace("tail[s]", "pre[s]")
    kernel = mx.fast.metal_kernel(
        name="raon_verify_mhc_simd_gating",
        source=source[:start] + _GATING + epilogue,
        input_names=["partial", "new_rows", "prm", "w", "eps"],
        output_names=["normed", "post_out", "res_out", "normed32"],
    )
    decode_kernel = norm.__globals__["decode_kernel"]

    def apply_norm(**kwargs):
        if kwargs["threadgroup"] == (640, 1, 1) and 2 <= kwargs["grid"][1] <= 8:
            return kernel(**kwargs)
        return decode_kernel("pass2_norm")(**kwargs)

    def select_kernel(name):
        return apply_norm if name == "pass2_norm" else decode_kernel(name)

    # Keep all package helpers and state shared while changing kernel lookup only for this verifier.
    local_globals = {**norm.__globals__, "decode_kernel": select_kernel}
    adapted = FunctionType(norm.__code__, local_globals, norm.__name__, norm.__defaults__, norm.__closure__)
    if not wrapped:
        return adapted
    closure = list(original.__closure__)
    closure[index] = CellType(adapted)
    return FunctionType(original.__code__, original.__globals__, original.__name__, original.__defaults__,
                        tuple(closure))
