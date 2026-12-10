# Vendored code

`mlx_lm_qwen4/`: the Qwen4 MoE text model for MLX, copied unchanged except for import paths (`mlx_lm.` → `vendor.mlx_lm_qwen4.`, keeping `mlx_lm.models.base` and `mlx_lm.models.cache` from the installed mlx_lm).

- Source: https://github.com/ml-explore/mlx-lm (MIT, `mlx_lm_qwen4/LICENSE`).
- `qwen4_exp/`: pull request ml-explore/mlx-lm#2140 "Add Qwen4 MoE", head `7b35ab57159442082a64f0a8282ea61b4940cd17` (one commit on `main` `3c5fda5c25`; open, not merged on 2026-12-09). It loads Qwen4 checkpoints (`model_type` `qwen4_moe`) with the `qwen4_exp` model of `main`.
- `kernels/` (`common`, `sparse_attention`, `gated_delta`, `ssm`, `bitlinear`) and `layers/` (`attention`, `recurrent`, `moe`, `common`): `main` `3c5fda5c25` (2026-12-01). The installed mlx_lm 0.32.2 has no `kernels/sparse_attention` and no `layers/` package.

Remove this folder once a released mlx_lm loads `qwen4_moe` and Raon Engine moves to that release.
