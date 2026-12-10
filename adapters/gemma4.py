"""Gemma 4 (MoE 26B-A4B and the dense sizes) with mlx_lm's gemma4 model code, fully in memory. Text only: mlx_lm drops
the vision and audio weights."""
from adapters.resident import *  # noqa: F401,F403
from adapters.resident import PATTERNS as _PATTERNS

NAME = "Gemma 4"
MODEL_TYPES = ("gemma4", "gemma4_text", "gemma4_unified")
REPO = "mlx-community/gemma-4-26b-a4b-it-4bit"
REVISION = "0d77464eeb233a2da68ebf9d7dc4edaac7db956d"  # pinned default revision
SIZE_GB = 15.4
PATTERNS = _PATTERNS + ["processor_config.json"]
