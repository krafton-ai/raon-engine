"""Shared part of the adapters of models that run fully in memory with their MLX model code: the model's own forward
pass, no expert offload, no draft, no reasoning effort steering (thinking is only on or off), the plain decode loop.
A family module imports these names and sets its own package, model types and loader."""
import mlx.core as mx

OFFLOAD = False  # Raon-1 mini's features (always-on expert offload, draft, two-stage head, disk embedding)
EFFORTS = ("none",)  # none turns thinking off
PATTERNS = ["*.json", "*.jinja", "tokenizer*", "vocab.json", "merges.txt", "model*.safetensors", "README.md",
            "LICENSE*", "NOTICE*"]
_MARK = "Zq7xRaonEngineEndOfTurnProbe"


def load(pkg, lazy=False):
    from mlx_lm import load as mlx_load
    return mlx_load(pkg, lazy=lazy)


def eval_cache_per_layer(model):
    pass


def set_effort(model, cache, effort):
    pass


def check_effort(model, effort):
    if effort not in (None, "none"):
        raise ValueError(f"this model has no reasoning effort steering: {effort!r} (use none or leave it unset)")


def greedy(G, logits):
    return int(mx.argmax(logits).item())


def next_token(G, logits):
    """greedy() as a pending array: the pipelined decode feeds it to the next step before reading it."""
    return mx.argmax(logits)


def raw_prefix(tok):
    """A raw completion starts with the BOS token when the chat template writes one (the template adds it for chat)."""
    bos = getattr(tok, "bos_token", None)
    template = getattr(tok, "chat_template", None) or ""
    return bos if bos and "bos_token" in template else ""


def end_of_turn(tok):
    """What the chat template puts after an assistant answer, read from the template itself."""
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": _MARK}]
    text = tok.apply_chat_template(msgs, tokenize=False)
    end = text[text.rindex(_MARK) + len(_MARK):]
    if not end:
        raise ValueError("the chat template puts nothing after an assistant answer")
    return end
