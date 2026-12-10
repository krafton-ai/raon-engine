"""Qwen4 MoE (Qwen4-35B-A3B) with the vendored mlx-lm qwen4_exp model code (vendor/README.md), fully in memory.
Text only: the MTP head and the vision tower are not loaded."""
from pathlib import Path

from adapters.resident import *  # noqa: F401,F403

NAME = "Qwen4 MoE"
MODEL_TYPES = ("qwen4_moe", "qwen4_exp")
REPO = "mlx-community/Qwen4-35B-A3B-4bit-text"
REVISION = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"  # pinned default revision
SIZE_GB = 31.3


def load(pkg, lazy=False):
    from mlx_lm.utils import load_model, load_tokenizer
    from vendor.mlx_lm_qwen4.qwen4_exp import Model, ModelArgs

    model, config = load_model(Path(pkg), lazy, get_model_classes=lambda config: (Model, ModelArgs))
    return model, load_tokenizer(Path(pkg), eos_token_ids=config.get("eos_token_id"))
