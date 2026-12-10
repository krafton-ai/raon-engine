"""Expert offload pieces shared by MoE models whose routed experts are MLX affine-quantized SwitchGLU weights (Gemma 4
26B-A4B, Qwen4 MoE). One expert = gate, up and down projections, each a weight (U32 codes), scales and biases (BF16):
nine file pieces into nine slot arrays, no global scales. An all-zero slot gives zero output (zero scales and biases
dequantize to zero weights), so it serves as the slot of dropped experts.

A family module imports these names and adds where its MoE layers are (moe_layers, expert_tensor_id), its router
(route_with_bias, router_weight32, guess_experts, top_k, correction_bias) and patch_offload, which swaps the class of its
own MoE modules for a subclass that calls Offload.decode_layer / Offload.prompt_layer (offload.py). Only the instances of
this model are changed, so other models with the same classes are not affected. Prompts use prompt mode scratch and
hand the cache the experts of their last rows (PROMPT_ADMIT_ROWS). A family module may set per-layer slot plans for
some cache sizes (TURBO_CACHE_PLANS, with TURBO_CACHE_PLANS_FOR naming the model they fit); other sizes, other models
and cache_split "even" spread the slots evenly."""
import numpy as np
import mlx.core as mx

EXPERT_OFFLOAD = True  # --expert-cache-gb turns the expert offload on (without it the model runs fully in memory)
TURBO_CACHE_PLANS = {}  # per-layer slot plans per cache size in GiB (family modules); without one the slots are even
# prompts: the cache takes the experts of each prompt call's last rows by last use (offload.py)
PROMPT_ADMIT_ROWS = 16
PACKAGE_NAMES = ()
PROJS = ("gate_proj", "up_proj", "down_proj")
KINDS = ("weight", "scales", "biases")
PARTS = [(p, m) for p in PROJS for m in KINDS]
SLOT_KEYS = tuple(f"{p}.{m}" for p, m in PARTS)
SLOT_PIECES = {pm: (i, 0) for i, pm in enumerate(PARTS)}  # (projection, kind) -> (slot array index, half)
DTYPES = {"U32": np.uint32, "BF16": np.uint16}  # BF16 kept as raw 16-bit words (numpy has no bfloat16)


def tensor_id(name, switch):
    """(layer, projection, kind) of an expert tensor `...layers.N<switch>proj.kind`, None for other tensors."""
    if switch not in name or "layers." not in name:
        return None
    p = name.split(".")
    return int(name.split("layers.")[1].split(".")[0]), p[-2], p[-1]


def record_layout(loc):
    """MoE layers, expert count, record bytes and the nine slot arrays [(key, shape, dtype)] of one expert, from
    store.locate()'s {(layer, proj, kind): (file, offset, bytes per expert, shape, dtype, n_experts)}."""
    layers = sorted({k[0] for k in loc})
    if not layers:
        raise ValueError("no MoE expert tensors found")
    for l in layers:
        for proj, kind in PARTS:
            if (l, proj, kind) not in loc:
                raise ValueError(f"layer {l}: missing {proj}.{kind} (experts must be affine-quantized with biases)")
    n_experts = {loc[(l, p, m)][5] for l in layers for p, m in PARTS}
    if len(n_experts) != 1:
        raise ValueError(f"expert counts differ between tensors: {sorted(n_experts)}")
    l0 = layers[0]
    parts = [(f"{p}.{m}", loc[(l0, p, m)][3], loc[(l0, p, m)][4]) for p, m in PARTS]
    rec = sum(int(np.prod(s)) * np.dtype(d).itemsize for _, s, d in parts)
    return layers, n_experts.pop(), rec, parts


def split_global_scales(gs):
    return None, None  # affine experts have no global scales


def slot_arrays(sw, n):
    """Zeroed arrays of n expert slots shaped like the switch module's expert tensors."""
    return {f"{p}.{m}": mx.zeros((n, *getattr(sw, p)[m].shape[1:]), getattr(sw, p)[m].dtype) for p, m in PARTS}


def n_experts_of(sw):
    return sw.gate_proj["weight"].shape[0], sw.down_proj["weight"].shape[0]


def install_experts(sw, arrays, gs_gate_up=None, gs_down=None):
    """Point the switch module's three projections at expert arrays (cache slots or a prompt buffer)."""
    for p, m in PARTS:
        getattr(sw, p)[m] = arrays[f"{p}.{m}"]


def prompt_attention_blockwise(model):
    pass


def linear_weight32(lin):
    """A linear layer's weight in float32, dequantized if the layer is quantized."""
    if "scales" in lin:
        return mx.dequantize(lin["weight"], lin["scales"], lin.get("biases"), lin.group_size, lin.bits,
                             mode=getattr(lin, "mode", "affine")).astype(mx.float32)
    return lin["weight"].astype(mx.float32)


_SUBCLASSES = {}


def swap_class(obj, call):
    """Give one module instance a subclass whose __call__ is `call` (its original call: type(obj)._offload_base)."""
    base = getattr(type(obj), "_offload_base", type(obj))
    sub = _SUBCLASSES.get((base, call))
    if sub is None:
        sub = _SUBCLASSES[(base, call)] = type(base.__name__, (base,), {"__call__": call, "_offload_base": base})
    obj.__class__ = sub
