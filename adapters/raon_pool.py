"""prompt_mode pool: compute a prompt's (token, expert) pairs in sub-batches with the expert kernel the model package
would pick for the whole prompt, so the results have the same bits as computing the prompt on all experts at once.
This reproduces the package's kernel choice (MergedSwitchGLU.sorted_down, MLX GatherQMM) and uses some of its
internal names (POOL_PACKAGE_NAMES); it is tied to the tested package revision."""
import numpy as np
import mlx.core as mx


QUANT = dict(group_size=16, bits=4, mode="nvfp4")  # the experts' quantization (checked by Offload for prompt_mode pool)
def supports_pool(sw):
    """The experts have the quantization this module's kernels assume."""
    return all(getattr(sw.gate_up, k, None) == v for k, v in QUANT.items())


# model package names this module needs (it reproduces the package's expert kernel choice)
POOL_PACKAGE_NAMES = ("_GATHER_SORT_MIN", "_GQMM_MIN_ROWS", "_GQMM_STATE", "_prompt_path", "_prompt_kernel", "_GQMM_SRC",
                      "_gqmm_header", "_prompt_dims_n", "_gather_down", "_exact_enabled", "_EXACT")


def kernel_class(G, pairs, n_exp):
    """The expert kernel the model package picks for a prompt layer of `pairs` (token, expert) pairs on all n_exp
    experts (MergedSwitchGLU.sorted_down, MLX GatherQMM), with the package's current thresholds (the draft's
    verification lowers the sort threshold and turns the prompt kernel off): small (unsorted, package gather_down),
    qmv (sorted but pairs < 4 n_exp: MLX qmv per pair), rhs (MLX gather_qmm_rhs), custom (the package's prompt
    kernel, the same bits as rhs)."""
    if pairs < G["_GATHER_SORT_MIN"]:
        return "small"
    if pairs < 4 * n_exp:
        return "qmv"
    return "custom" if pairs >= G["_GQMM_MIN_ROWS"] and G["_prompt_path"]() else "rhs"


def _gqmm_custom(G, x, w, scales, gs, idx, n_exp):
    """The package's prompt gather_qmm kernel without its row guards (sorted idx); small inputs padded to n_exp
    entries because MLX passes tiny inputs in the constant address space, which the kernel does not take."""
    experts, n = w.shape[0], w.shape[1]
    k = x.shape[-1]
    rows = x.size // k
    sidx = idx.reshape(-1).astype(mx.int32)
    offsets = (sidx[None, :] < mx.arange(experts, dtype=mx.int32)[:, None]).astype(mx.int32).sum(axis=1)
    gs = gs.astype(mx.float32)
    if experts < n_exp:
        offsets = mx.concatenate([offsets, mx.full((n_exp - experts,), rows, mx.int32)])
        gs = mx.concatenate([gs, mx.zeros((n_exp - experts,), mx.float32)])
    tiles = min(rows, (rows + 63) // 64 + experts - 1)
    y = G["_prompt_kernel"]("gather_qmm", ["x", "w", "scales", "global_scale", "offsets", "dims"], ["y"],
                            G["_GQMM_SRC"], G["_gqmm_header"]())(
        inputs=[x.reshape(rows, k), mx.contiguous(w), mx.contiguous(scales), gs, offsets,
                G["_prompt_dims_n"]((rows, n, k, experts))],
        template=[("GS", QUANT["group_size"]), ("BITS", QUANT["bits"]), ("BN", 64), ("BK", 32), ("WM", 1), ("WN", 4), ("NS", 4)],
        grid=(32 * (n // 64), 4 * tiles, 1), threadgroup=(32, 4, 1),
        output_shapes=[(rows, n)], output_dtypes=[x.dtype])[0]
    return y.reshape(*x.shape[:-1], n)


def _proj(G, cls, x, w, s, gs, idx, n_exp):
    if cls == "custom" and (G["_GQMM_STATE"].get("ok") is not True or x.dtype != mx.bfloat16
                            or x.size // x.shape[-1] < G["_GQMM_MIN_ROWS"] or not G["_prompt_path"]()):
        cls = "rhs"  # kernel unavailable, a non-bf16 input, or a small sub-batch -> MLX's rhs kernel (the same bits)
    if cls == "custom":
        return _gqmm_custom(G, x, w, s, gs, idx, n_exp)
    return mx.gather_qmm(x, w, s, None, rhs_indices=idx, transpose=True, **QUANT,
                         global_scale=gs, sorted_indices=(cls == "rhs"))


def expert_pairs(G, sw, xrows, W, gs, ids, cls, n_exp):
    """Expert outputs [n, D] of rows xrows [n, D] on rows `ids` of the buffers W (gu_w, gu_s, dn_w, dn_s) with global
    scales gs (gate_up, down), through kernel class cls whatever the buffer's expert count and n are: rhs and custom
    get pad rows (zeros, discarded) so MLX keeps its rhs kernel (it needs >= 16 rows and >= 4 per buffer expert); qmv
    passes unsorted so MLX never switches to rhs."""
    n = len(ids)
    order = np.argsort(ids, kind="stable")
    ids_s = np.asarray(ids)[order].astype(np.uint32)
    pad = max(0, 16 - n, 4 * W["gu_w"].shape[0] - n) if cls in ("rhs", "custom") else 0
    D = xrows.shape[-1]
    xs = xrows[mx.array(order.astype(np.uint32))]
    if pad:
        xs = mx.concatenate([xs, mx.zeros((pad, D), xs.dtype)])
        ids_s = np.concatenate([ids_s, np.full(pad, ids_s[-1], np.uint32)])
    m = n + pad
    x4 = xs.reshape(m, 1, 1, D)
    idx = mx.array(ids_s).reshape(m, 1)
    g = _proj(G, cls, x4, W["gu_w"], W["gu_s"], gs[0], idx, n_exp)
    h = g.shape[-1] // 2
    a = sw.activation(g[..., :h], g[..., h:])
    if (cls == "small" and G["_exact_enabled"]() and a.dtype == mx.bfloat16
            and G["_EXACT"].get("gather_down") is not False):
        y = G["_gather_down"](a, W["dn_w"], W["dn_s"], gs[1], idx, 8, 2)  # as the package's _switch_down and its guards
    else:
        y = _proj(G, cls, a, W["dn_w"], W["dn_s"], gs[1], idx, n_exp)
    y = y.reshape(m, -1)[:n]
    inv = np.empty(n, np.int64)
    inv[order] = np.arange(n)
    return y[mx.array(inv.astype(np.uint32))]
