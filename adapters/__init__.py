"""Model adapters: everything specific to one model family.

`model` is Raon-1 mini's adapter: the default, and the one the expert offload, the draft and the benchmark use.
for_model() picks the adapter of a model (a local folder or a Hugging Face repo id) from its config.json `model_type`.
Gemma 4 and Qwen4 MoE run with their MLX model code, fully in memory (resident.py) or with the expert offload
(affine_moe.py)."""
import json
from importlib import import_module
from pathlib import Path

from adapters import raon as model  # noqa: F401

FAMILIES = ("raon", "gemma4", "qwen4")


def by_name(name):
    if name not in FAMILIES:
        raise ValueError(f"unknown model family {name!r}: {', '.join(FAMILIES)}")
    return import_module(f"adapters.{name}")


def for_config(config):
    mt = config.get("model_type")
    for name in FAMILIES:
        ad = by_name(name)
        if mt in ad.MODEL_TYPES:
            return ad
    raise ValueError(f"unsupported model_type {mt!r}: Raon Engine runs "
                     + ", ".join(f"{by_name(n).NAME} ({', '.join(by_name(n).MODEL_TYPES)})" for n in FAMILIES))


def for_model(name, revision=None):
    """The adapter of a local model folder or a Hugging Face repo id (only its config.json is fetched)."""
    if Path(name).is_dir():
        return for_config(json.loads((Path(name) / "config.json").read_text()))
    for n in FAMILIES:
        ad = by_name(n)
        if name.lower() == ad.REPO.lower():  # Hugging Face repo ids ignore case
            return ad
    if name.startswith((".", "/", "~")) or name.count("/") != 1:
        raise FileNotFoundError(f"model folder not found: {name}")
    from huggingface_hub import hf_hub_download
    return for_config(json.loads(Path(hf_hub_download(name, "config.json", revision=revision)).read_text()))
