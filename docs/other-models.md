# Gemma 4 and Qwen4 MoE

Raon Engine also runs Gemma 4 26B-A4B and Qwen4 35B-A3B. Pass a Hugging Face repo id or a local folder to `--model`; the model family is read from the package's `config.json`.

- [Packages](#packages)
- [Running](#running)
- [Expert cache on SSD](#expert-cache-on-ssd)
- [Speculative decoding](#speculative-decoding)
- [Chat turns](#chat-turns)
- [Speed on M4 Max](#speed-on-m4-max)
- [Quality against the model in memory](#quality-against-the-model-in-memory)
- [Limitations](#limitations)

## Packages

| Family | Default package | Download | Model code | Draft for `--draft` |
| --- | --- | ---: | --- | --- |
| Gemma 4 | `mlx-community/gemma-4-26b-a4b-it-4bit` | 15.4 GB | mlx_lm `gemma4` | `z-lab/gemma-4-26B-A4B-it-DFlash` |
| Qwen4 MoE | `mlx-community/Qwen4-35B-A3B-4bit-text` | 31.3 GB | vendored mlx-lm `qwen4_exp` ([vendor/README.md](../vendor/README.md)) | `RadixArk/Qwen4-35B-A3B-Dflash2` |

Models and drafts are downloaded on first use at pinned revisions.

## Running

```bash
venv/bin/python generate.py --model mlx-community/gemma-4-26b-a4b-it-4bit
venv/bin/python generate.py --model mlx-community/gemma-4-26b-a4b-it-4bit --expert-cache-gb 8 --draft
venv/bin/python server.py --model mlx-community/Qwen4-35B-A3B-4bit-text --expert-cache-gb 8
venv/bin/python bench.py --model mlx-community/Qwen4-35B-A3B-4bit-text --runs turbo:8,turbo:8:draft --repeat 3
```

`generate.py`, `server.py` and `bench.py` take the same options as for Raon-1 mini. Options that apply to each family are listed in [Usage](usage.md#gemma-4-and-qwen4-moe).

`--thinking` (server: `chat_template_kwargs.enable_thinking`) turns thinking on through the chat template. The thinking text is part of the answer.

The 2-bit output head and reasoning effort steering are for Raon-1 mini only.

## Expert cache on SSD

Without `--expert-cache-gb`, these models run fully in memory with their MLX model code. With it, the routed experts stay on the SSD and an expert cache of that size holds the ones in use, as for Raon-1 mini. This is experimental.

- **Sizes.** Any size from 8 experts per layer up to all experts works: 12.0 GiB of experts for Gemma 4 26B-A4B, 16.9 GiB for Qwen4 35B-A3B.
- **Per-layer plans.** Slots are split over the layers by a per-layer plan where one exists, and evenly otherwise (`--cache-split even` forces the even split). Plans exist for Gemma 4 at 4 and 8 GiB and for Qwen4 at 4, 6, 8 and 10 GiB.
- **Prompts.** Prompts go through a buffer of all experts of a layer (`--prompt-mode scratch`). The experts of the prompt's last tokens are left in the cache, so the answer does not start on the previous answer's experts.
- **Cache bonus.** A fixed value is added to the router's logits for cached experts. It is not yet calibrated against quality.
- **Qwen4 tables.** With the expert cache, Qwen4 MoE also reads its token embedding and its n-gram PLE tables (16 hash tables in layer 1, 10.7 GiB) from the model files row by row, with the same outputs as tables in memory. `--resident-tables` keeps them in memory (11.0 GiB more) and allows the decode pipeline below.
- **Gemma 4 embedding.** Gemma 4's token embedding is also its output head, so it stays in memory.

### How the plans were made

As for Raon-1 mini: the routing of 128 prompts from the eight benchmark domains (not the evaluation prompts) was recorded on the model in memory, the engine's cache rules were simulated layer by layer, and slots were given where they cut the dropped routing weight per token most.

A plan is kept only for sizes where, on 64 other prompts, its point estimates were not worse than the even split. That rule was set after the results of the first 32 of the 64 prompts had been seen.

KL, plan − even (negative = plan better, 95% intervals):

| Model | Size | Plan − even |
| --- | --- | --- |
| Qwen4 35B-A3B | 4 GiB | −0.217 [−0.322, −0.123] |
| Qwen4 35B-A3B | 6 GiB | −0.085 [−0.140, −0.031] |
| Qwen4 35B-A3B | 8 GiB | −0.040 [−0.072, −0.010] |
| Qwen4 35B-A3B | 10 GiB | −0.017 [−0.033, −0.002] |
| Gemma 4 26B-A4B | 4 GiB | −0.017 [−0.050, +0.011] (plan kept, not shown to be better) |
| Gemma 4 26B-A4B | 6 GiB | +0.0002 [−0.020, +0.029] (even kept) |
| Gemma 4 26B-A4B | 8 GiB | −0.0029 [−0.0061, −0.0004] |
| Gemma 4 26B-A4B | 10 GiB | +0.0063 [−0.002, +0.023] (even kept) |

Memory is the same with either split. Speed was not measured exclusively.

### Decode pipeline

Plain decoding submits the next token's step while the current token is still on the GPU, then reads it, so the GPU does not wait for Python between tokens. Tokens and logits are the same as without it, and a step built ahead of a stop is undone.

It is off for Qwen4 MoE with its tables on disk, because each step needs its token on the CPU. `RAON_PLAIN_PIPELINE=0` turns it off.

Measured gain (M4 Max, not an exclusive speed test):

| Model | Setting | Without → with |
| --- | --- | --- |
| Gemma 4 26B-A4B | in memory | 109 → 128 tok/s |
| Gemma 4 26B-A4B | 8 GiB expert cache | 114 → 121 tok/s |
| Qwen4 35B-A3B | in memory | 68 → 75 tok/s |
| Qwen4 35B-A3B | 8 GiB, `--resident-tables` | 68 → 70 tok/s |

## Speculative decoding

`--draft` uses a public draft (see [Packages](#packages)). Its linear layers are quantized to 4 bits at load; a bfloat16 draft accepted no more tokens.

- **How it works.** The draft reads the hidden states of a few of the model's layers and proposes a block of tokens. The model checks the first 4 (Gemma 4) or 7 (Qwen4) in one call and keeps its own tokens up to the first mismatch.
- **Greedy requests only.** A sampled request decodes plainly.
- **Rejected rows.** Rows after the kept ones are removed exactly: the KV caches are cut, Qwen4's recurrent states are recomputed for the kept rows, its n-gram cache is rebuilt, and the expert cache counts only the kept rows' experts.
- **Fallback.** As for Raon-1 mini, the draft pauses where few proposals pass. After 4 calls, if the running average of tokens per call is below 3.0 (Gemma 4) or 2.5 (Qwen4), the next 32 tokens are decoded plainly (64, 128, up to 256 while it stays low). `RAON_FALLBACK_BELOW` sets the level (0 = never pause).
- **Memory.** The draft adds 0.3–0.6 GB.
- **Output.** With the model in memory, a call of several rows rounds differently in bfloat16 than one-row calls, so the answer can differ where the top two logits are close. With the expert cache, all rows of a call use the cache as it was at the call's start, and the draft lowers quality more (see [Quality](#quality-against-the-model-in-memory)).

## Chat turns

The next chat turn reuses the previous turn's KV cache.

- When the template renders an earlier answer differently from how it was generated, the cache is cut back to the longest common token prefix and only the rest is processed. Gemma 4 26B-A4B drops the empty thinking block after the generation prompt, and thinking text is dropped from earlier turns.
- A cache that cannot be cut back keeps a copy taken where the last user turn ends. This applies to Qwen4 MoE's recurrent state and to Gemma 4's sliding window once a conversation passes 1,024 tokens. The next turn starts from that copy.

## Speed on M4 Max

| Model | Setting | Decode tok/s, general | Decode tok/s, structured | Prefill tok/s ~2K / ~8K | Time to first token ~2K / ~8K | Peak memory, 8K prompt (GB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 26B-A4B | in memory | 127.8 (127.4–128.2) | 128.4 (128.0–128.8) | 1638 / 1171 | 1.27 / 7.00 s | 19.5 (20.8) |
| Gemma 4 26B-A4B | in memory, `--draft` | 133.0 (132.7–133.2) | 142.3 (141.9–142.8) | 1603 / 1154 | 1.30 / 7.11 s | 20.0 (21.2) |
| Gemma 4 26B-A4B | 8 GiB expert cache | 121.1 (121.0–121.2) | 122.1 (122.0–122.3) | 1268 / 1030 | 1.69 / 8.01 s | 15.9 (16.7) |
| Gemma 4 26B-A4B | 8 GiB expert cache, `--draft` | 136.9 (136.5–137.2) | 143.3 (143.1–143.4) | 1242 / 1016 | 1.72 / 8.12 s | 16.4 (17.2) |
| Qwen4 35B-A3B | 8 GiB expert cache | 70.3 (68.9–71.7) | 71.9 (71.3–72.4) | 931 / 1202 | 2.25 / 6.87 s | 16.9 (17.6) |
| Qwen4 35B-A3B | 8 GiB expert cache, `--draft` | 97.2 (95.8–98.6) | 121.1 (120.4–121.8) | 952 / 1205 | 2.21 / 6.87 s | 17.5 (18.2) |
| Qwen4 35B-A3B | 8 GiB, `--resident-tables` | 76.3 (75.5–77.1) | 77.1 (76.2–78.0) | 909 / 1191 | 2.31 / 6.95 s | 28.8 (29.4) |
| Qwen4 35B-A3B | 8 GiB, `--resident-tables --draft` | 104.3 (104.1–104.6) | 126.0 (125.1–126.9) | 878 / 1165 | 2.39 / 7.11 s | 29.3 (30.0) |

Drafted tokens per call: Gemma 4 4.0, Qwen4 4.9. Share of tokens decoded by the fallback: 35–39%.

**Method.** Exclusive runs on M4 Max (macOS 27.0.1, MLX 0.32.4, native expert reads built, no other GPU work), `bench.py`, 2026-12-09.

- Prompts: the 32 general and 8 structured prompts of `bench_prompts.jsonl` and `bench_structured.jsonl`, each a new conversation with the chat template, greedy, thinking off, up to 256 new tokens.
- The expert cache stays warm across prompts; the model files are dropped from the OS cache at the start.
- Three fresh processes per setting. Ranges are 95% intervals over them. Decode excludes the first token.
- Prefill: generated record lists of about 2,048 and 8,192 tokens, two of each per process.
- Peak memory: MLX's peak during the 8K prompt, with macOS's peak process footprint in parentheses.
- Qwen4 35B-A3B fully in memory (about 32 GB) was not measured; it does not fit the 28 GiB budget of an exclusive run on this Mac.
- The `--draft` decode numbers are from 2026-12-10 with the acceptance fallback; their prefill and memory columns are from 2026-12-09 (the fallback does not change prefill).

**Draft − plain** (decode tok/s, positive = the draft is faster, 95% intervals):

| Model | Setting | General | Structured |
| --- | --- | ---: | ---: |
| Gemma 4 26B-A4B | in memory | +5.1 (+4.9 to +5.4) | +13.9 (+13.5 to +14.3) |
| Gemma 4 26B-A4B | 8 GiB expert cache | +15.7 (+15.4 to +16.1) | +21.3 (+21.0 to +21.5) |
| Qwen4 35B-A3B | 8 GiB expert cache | +27.0 (+25.0 to +28.9) | +49.0 (+48.5 to +49.4) |
| Qwen4 35B-A3B | 8 GiB, `--resident-tables` | +27.6 (+26.5 to +28.7) | +48.5 (+47.9 to +49.0) |

The draft gains most on code (Gemma 4 +45 to +59, Qwen4 +131 to +135). It still loses where it accepts few tokens: Gemma 4 on KMMLU (−48 in memory, −37 with the cache; short answers end before the fallback starts), IFEval (−27, −15) and Korean instructions (−26, −15), and Qwen4 on IFEval (−1 to −5).

## Quality against the model in memory

The same model fully in memory is the reference. Each setting answers 56 held-out prompts (32 short, 16 with thinking, 8 of about 4,000 tokens; greedy, 96 to 192 new tokens). The model in memory is then fed the setting's own tokens and compared at every step.

- Top-1: the share of tokens the model in memory would also have picked (lower is worse).
- KL: KL(in memory ‖ setting) (higher is worse).
- 95% intervals over prompts (bootstrap). M4 Max, 2026-12-10.

| Model | Setting | Top-1 | KL | Long prompts: top-1 / KL | Tokens ranked more than 5 logits lower |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 26B-A4B | 8 GiB expert cache | 0.9905 (0.9874–0.9935) | 0.0063 (0.0039–0.0092) | 0.9844 / 0.0213 | 0 |
| Gemma 4 26B-A4B | 8 GiB, `--draft` | 0.9854 (0.9800–0.9903) | 0.0120 (0.0047–0.0219) | 0.9674 / 0.0260 | 5 |
| Qwen4 35B-A3B | 8 GiB expert cache | 0.9526 (0.9390–0.9650) | 0.0536 (0.0347–0.0773) | 0.9341 / 0.0686 | 7 |
| Qwen4 35B-A3B | 8 GiB, `--draft` | 0.9473 (0.9358–0.9588) | 0.0673 (0.0480–0.0884) | 0.9271 / 0.1171 | 16 |

With an 8 GiB cache, Qwen4 35B-A3B picks a different token from the model in memory about 1 step in 21, and Gemma 4 26B-A4B about 1 in 100. The first different token changes the rest of the answer. Qwen4's tables on disk or in memory give the same logits.

Draft − plain (same prompts; negative top-1 = the draft is worse):

- Gemma 4: top-1 −0.0051 (−0.0092 to −0.0015), KL +0.0057 (−0.0009 to +0.0152)
- Qwen4: top-1 −0.0052 (−0.0140 to +0.0035), KL +0.0137 (−0.0048 to +0.0318)

With the model in memory, the draft had top-1 0.9967 (Gemma 4) and 0.9752 (Qwen4), from bfloat16 rounding of the multi-row call.

Other cache sizes (64 other prompts, 96 new tokens, point estimates, top-1 / KL):

| Model | 4 GiB | 6 GiB | 8 GiB | 10 GiB |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | 0.954 / 0.099 | 0.973 / 0.043 | 0.990 / 0.007 | 0.993 / 0.004 |
| Qwen4 35B-A3B | 0.886 / 0.319 | 0.923 / 0.161 | 0.941 / 0.097 | 0.952 / 0.060 |

## Limitations

- The expert cache for these models is experimental: the cache bonus is not calibrated, and quality was measured only as above.
- `--draft` uses the public drafts as published and applies to greedy requests only.
- With the expert cache, answers depend on earlier requests, as for Raon-1 mini.
