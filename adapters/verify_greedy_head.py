"""Reduce long greedy MXFP8 verification to token IDs on supported Metal devices."""
import hashlib
from collections import deque
from functools import wraps
from pathlib import Path

import mlx.core as mx

_VOCABULARY = 259840
_HEAD_SHARD = "model-00001-of-00004.safetensors"
_HEAD_SHA256 = "570795b64521af96719c7ed18cb50fa30a5f649743f943df92890793d02fc047"


def check_checkpoint(model_path):
    if mx.__version__ != "0.32.4" or mx.default_device() != mx.gpu:
        raise ValueError("The Metal greedy head requires MLX 0.32.4 with the Metal GPU")
    with (Path(model_path) / _HEAD_SHARD).open("rb") as shard:
        if hashlib.file_digest(shard, "sha256").hexdigest() != _HEAD_SHA256:
            raise ValueError("The Metal greedy head requires the pinned Raon-1 mini MLX weights")
    return Path(model_path) / _HEAD_SHARD


def load_projection(model_path):
    check_checkpoint(model_path)
    try:
        from adapters._greedy_head import CompactHead
    except ImportError as exc:
        raise RuntimeError("Build the Metal greedy head with native/greedy_head/build.sh") from exc

    shader = Path(__file__).resolve().parents[1] / "native" / "greedy_head" / "projection.metal"
    return CompactHead(shader.read_text())


def verified_prefix(predictions, proposal):
    """Return the accepted prefix and correction, or defer to exact scoring."""
    for index, token in enumerate(predictions):
        if token >= _VOCABULARY:
            return None
        if index == len(proposal) or token != proposal[index]:
            return index, token
    raise ValueError("Greedy verification is missing the correction row")


def use_greedy_output_head(generator, package, projection, *, partitioned=False):
    owner = generator.model
    head = owner.lm_head
    if partitioned:
        recent = deque(maxlen=64)

        def project(hidden, tokens):
            hints = None
            if len(tokens) == 8:
                candidates = list(dict.fromkeys([*tokens, *reversed(recent)]))
                capacity = 32 if len(candidates) <= 32 else 80
                candidates.extend([candidates[0]] * (capacity - len(candidates)))
                hints = mx.array(candidates, dtype=mx.uint32)
            return projection.score(hidden, hints)
    else:
        if (getattr(head, "mode", None) != "mxfp8" or head.group_size != 32 or head.bits != 8
                or "bias" in head or head.get("biases") is not None):
            raise ValueError("The Metal greedy head requires an MXFP8 output projection")
        weight, scales = head["weight"], head["scales"]

        def project(hidden, tokens):
            return projection.score(mx.contiguous(hidden.reshape(-1, 2560)), weight, scales)
    state = package["_STATE"]
    accept = generator._accept_greedy
    stream = generator._stream
    verify = generator._verify
    exact_logits = None
    active = False

    @wraps(verify)
    def verify_rows(cache, tokens):
        nonlocal exact_logits
        exact_logits = None
        if not active or len(tokens) not in (6, 7, 8):
            return verify(cache, tokens)
        original = package["_output_head"]

        def score(model, hidden):
            nonlocal exact_logits
            if (model is not owner or not state.verify or hidden.dtype != mx.bfloat16
                    or hidden.shape != (1, len(tokens), 2560)):
                return original(model, hidden)
            capture = state.capture
            fused_rows, gather_sort_min = package["_FUSED_ROWS"], package["_GATHER_SORT_MIN"]

            def fallback():
                previous = (state.verify, state.capture, package["_FUSED_ROWS"], package["_GATHER_SORT_MIN"])
                state.verify, state.capture = True, capture
                package["_FUSED_ROWS"], package["_GATHER_SORT_MIN"] = fused_rows, gather_sort_min
                try:
                    return original(model, hidden)[0]
                finally:
                    state.verify, state.capture, package["_FUSED_ROWS"], package["_GATHER_SORT_MIN"] = previous

            exact_logits = fallback
            return project(hidden, tokens)[None]

        package["_output_head"] = score
        try:
            return verify(cache, tokens)
        finally:
            package["_output_head"] = original

    @wraps(accept)
    def accept_greedy(logits, proposal, tokens, *rest):
        nonlocal exact_logits
        fallback, exact_logits = exact_logits, None
        if fallback is None:
            return accept(logits, proposal, tokens, *rest)
        decision = verified_prefix(logits.tolist(), proposal)
        if decision is None:
            return accept(fallback(), proposal, tokens, *rest)
        return *decision, None

    @wraps(stream)
    def run(ids, max_tokens, eos, sampling, effort=None):
        nonlocal active, exact_logits
        active = len(ids) > generator.draft.window and (sampling is None or sampling.greedy)
        try:
            if active and partitioned:
                for token in stream(ids, max_tokens, eos, sampling, effort):
                    recent.append(token)
                    yield token
            else:
                yield from stream(ids, max_tokens, eos, sampling, effort)
        finally:
            active = False
            exact_logits = None
            if partitioned:
                recent.clear()

    generator._verify = verify_rows
    generator._accept_greedy = accept_greedy
    generator._stream = run
