"""Bind exact single-token kernels to the supported model's own modules."""
from functools import wraps
from threading import Lock

from adapters.mla_rotary_score import single_mla_forward
from adapters.single_rda_fusion import single_rda_forward
from adapters.verify_shared_activation import shared_projection_forward


_install_lock = Lock()


def enabled(module):
    active = getattr(module, "_raon_plain_metal", False)
    return active() if callable(active) else active


def install(model, package, *, active=True):
    exact = package.get("_exact_enabled")
    if exact is None or not exact():
        return

    with _install_lock:
        if not package.get("_raon_plain_metal_installed", False):
            rda = single_rda_forward(package, enabled)
            mla = single_mla_forward(package, enabled)
            shared = shared_projection_forward(package, enabled, 1, 1)
            if rda is None or mla is None or shared is None:
                return

            package["_rda_fold_decode"] = rda(package["_rda_fold_decode"])
            for cls, bind in ((package["MLA"], mla), (package["MLP"], shared)):
                cls.__call__ = bind(cls.__call__)
            package["_raon_plain_metal_installed"] = True

    for layer in model.model.layers:
        object.__setattr__(layer.self_attn, "_raon_plain_metal", active)
        module = layer.moe.shared_experts if layer.is_moe else layer.mlp
        if module is not None:
            object.__setattr__(module, "_raon_plain_metal", active)
    return True


def use_fallback_plain_metal(generator, package, offloader, *, partitioned_head=False):
    if not install(generator.model, package, active=lambda: offloader.plain_decode):
        return
    from adapters.two_stage_head_selection import use_indexed_two_stage_rescore
    from adapters.verify_combined_expert_gate import CombinedSingleExpertGate
    from adapters.verify_stable_sampling import stable_plain_chunk

    offloader.plain_shared_gate = CombinedSingleExpertGate(package)
    hint_active = False
    hint = None

    def remember_hint(value):
        nonlocal hint
        if hint_active:
            hint = value

    def take_hint():
        nonlocal hint
        result, hint = hint, None
        return result

    use_indexed_two_stage_rescore(package, generator.model, offloader, remember_hint, partitioned=partitioned_head)
    original = stable_plain_chunk(generator._plain_chunk, package, take_hint)
    previous_head = package["_output_head"]
    model = generator.model

    def output_head(owner, hidden):
        if owner is model and offloader.plain_decode and offloader.stash_all is not None:
            # The final hidden state depends on all routed expert reads for the token.
            offloader.record_verify_slot_reads(hidden)
        return previous_head(owner, hidden)

    package["_output_head"] = output_head

    @wraps(original)
    def fallback(cache, bonus, n_tok, sp, key, pres, eos):
        nonlocal hint_active, hint
        previous = offloader.plain_decode
        offloader.plain_decode = True
        hint_active = not sp.greedy and pres is None and 0 < sp.top_k <= 64
        try:
            return (yield from original(cache, bonus, n_tok, sp, key, pres, eos))
        finally:
            hint_active, hint = False, None
            offloader.plain_decode = previous

    generator._plain_chunk = fallback
