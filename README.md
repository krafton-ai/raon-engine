# Raon Engine

**Run models fast on Apple silicon with less memory.**

Raon Engine supports Raon-1 mini, Gemma 4 26B-A4B and Qwen4 35B-A3B. It keeps expert weights on SSD, caches the
ones it needs most, and reads missing experts in the background during generation.

![license: MIT](https://img.shields.io/badge/license-MIT-blue) ![platform: Apple silicon](https://img.shields.io/badge/platform-Apple%20silicon%20macOS-lightgrey) ![python: 3.13](https://img.shields.io/badge/python-3.13-blue) ![MLX](https://img.shields.io/badge/MLX-0.32.4-orange)

[Supported models](#supported-models) · [Quick start](#quick-start) · [Choosing the cache size](#choosing-the-cache-size) · [Speed by Mac](#speed) · [Quality](#quality) · [Usage](docs/usage.md)

**On M4 Max, Raon Engine measured 307.3 tok/s on structured prompts and 132.1 tok/s on general prompts
at 14.01 GB peak process footprint, using an 8 GiB expert cache, the 2-bit output head and DFlash2.**

In the Q4_K_M cache-quality evaluation, the 8 GiB score minus the all-expert reference was **+0.4 percentage points** on
GSM8K and **−2.1 points** on LiveCodeBench v6.
[Speed benchmark](#m4-max-deployment-comparison) ·
[Quality benchmarks](docs/quality-benchmarks.md)

## Supported models

| Model | Package (`--model`) | Download | Experts on SSD | Speculative decoding (`--draft`) | 2-bit output head |
|---|---|---:|---|---|---|
| Raon-1 mini | `KRAFTON/Raon-1-mini-mlx` (default) | 18.7 GB | always, 4–10 GiB cache | DFlash2, greedy and sampled | yes |
| Gemma 4 26B-A4B | `mlx-community/gemma-4-26b-a4b-it-4bit` | 15.4 GB | optional (`--expert-cache-gb`) | z-lab DFlash, greedy | — |
| Qwen4 35B-A3B | `mlx-community/Qwen4-35B-A3B-4bit-text` | 31.3 GB | optional (`--expert-cache-gb`) | RadixArk DFlash2, greedy | — |

Decode speed on general prompts, M4 Max, 8 GiB expert cache with `--draft`: Raon-1 mini 132.1 tok/s (with the 2-bit
head), Gemma 4 26B-A4B 136.9 tok/s, Qwen4 35B-A3B 97.2 tok/s. Details for Gemma 4 and Qwen4: [Other models](#other-models).

## Quick start

Use an Apple silicon Mac, Python 3.13 and about 19 GB of free disk. The first run downloads the model.

```bash
git clone https://github.com/krafton-ai/raon-engine && cd raon-engine
./install.sh
venv/bin/python generate.py --expert-cache-gb 7
```

For the 8 GiB M4 Max setup above, run:

```bash
venv/bin/python generate.py --expert-cache-gb 8 --two-stage-head --draft --prompt-cache-gb 0.25
```

[CLI options, Python API and OpenAI-compatible server](docs/usage.md)

### Other models

`--model` also takes Gemma 4 and Qwen4 MoE packages (a Hugging Face repo id or a local folder). The family is read
from the package's `config.json`. By default these models run fully in memory with their MLX model code. With
`--expert-cache-gb`, Gemma 4 26B-A4B and Qwen4 MoE keep their routed experts on the SSD with an expert cache of that
size, as Raon-1 mini does (experimental). Any size from 8 experts per layer up to all experts works (12.0 GiB of
experts for Gemma 4 26B-A4B, 16.9 GiB for Qwen4 35B-A3B); the slots are split over the layers by a per-layer plan
where the model has one (see below) and evenly otherwise, prompts go through a buffer of all experts of a layer
(`--prompt-mode scratch`) and leave the experts of their last tokens in the cache (so the answer does not start on the
previous answer's experts), and the cache bonus is a fixed value on the router's logits that is not yet calibrated
against quality. With the expert cache, Qwen4 MoE also reads its token embedding and its n-gram PLE tables (16 hash
tables in layer 1, 10.7 GiB) from the model files row by row: each call hashes its tokens' n-grams on the CPU and
reads only those rows, with the same outputs as the tables in memory. A step's rows need its token on the CPU, so the
next decode step cannot be submitted before the CPU has read the current token; `--resident-tables` keeps the tables
in memory (11.0 GiB more) and allows the decode pipeline below. Gemma 4's token embedding is also its output head, so
it stays in memory. Plain decoding of these models builds and submits the next token's step from the current token
while it is still on the GPU, then reads it, so the GPU does not wait for Python between tokens. The tokens and logits
are the same as without it; a step built ahead of a stop is undone, so the caches end as without it. Measured decode
gain (M4 Max, not an exclusive speed test): Gemma 4 26B-A4B in memory 109 → 128 tok/s, with an 8 GiB expert cache 114
→ 121; Qwen4 35B-A3B in memory 68 → 75, with an 8 GiB expert cache and `--resident-tables` 68 → 70. With the tables on
disk it is off (no gain measured: the step waits for the token there anyway). `RAON_PLAIN_PIPELINE=0` turns it off.

Their cache plans are made as Raon-1 mini's: the routing of 128 prompts from the eight benchmark domains (not the
evaluation prompts) on the model in memory, the engine's cache rules simulated layer by layer, and the slots handed
out where they cut the dropped routing weight per token most. A plan is kept only for sizes where, on 64 other
prompts (the original's step-forced top-1 and KL on the decode path), its point estimates were not worse than the
even split: Gemma 4 26B-A4B 4 and 8 GiB, Qwen4 35B-A3B 4, 6, 8 and 10 GiB; other sizes and `--cache-split even`
spread the slots evenly. That rule was set after the results of the first 32 of the 64 prompts had been seen. KL
plan − even (negative = plan better, 95% intervals): Qwen4 4 GiB −0.217 [−0.322, −0.123], 6 GiB −0.085 [−0.140,
−0.031], 8 GiB −0.040 [−0.072, −0.010], 10 GiB −0.017 [−0.033, −0.002]; Gemma 4 8 GiB −0.0029 [−0.0061, −0.0004].
The other Gemma 4 calls are within noise: 4 GiB −0.017 [−0.050, +0.011] (plan kept, not shown to be better), 6 GiB
+0.0002 [−0.020, +0.029] and 10 GiB +0.0063 [−0.002, +0.023] (kept even). Memory is the same; speed was not measured
exclusively.

`--draft` uses a public draft for these models, downloaded on first use at a pinned revision: z-lab's DFlash draft for
Gemma 4 26B-A4B (`z-lab/gemma-4-26B-A4B-it-DFlash`) and RadixArk's DFlash2 draft for Qwen4 35B-A3B
(`RadixArk/Qwen4-35B-A3B-Dflash2`); their linear layers are quantized to 4 bits at load (a bfloat16 draft accepted no
more tokens). The draft reads the hidden states of a few of the model's layers and proposes a block of tokens; the
model checks the first 4 (Gemma 4) or 7 (Qwen4) of them in one call and keeps its own tokens up to the first
mismatch. Greedy requests only: a sampled request decodes plainly. The rows after the kept ones are taken back out
exactly: the KV caches are cut (a sliding window's arrays too), Qwen4's recurrent states are recomputed for the kept
rows from the state before the call, its n-gram cache is rebuilt from the kept token ids, and the expert cache
accounts only the kept rows' experts (the logits and caches after a call do not depend on the rejected rows). As
Raon-1 mini's draft does, it pauses where few proposals pass: after 4 calls, when the running average of tokens per
call (0.7 old + 0.3 new) is below 3.0 (Gemma 4) or 2.5 (Qwen4), the level where a call costs as much as the tokens it
yields would cost one by one on M4 Max, the next 32 tokens are decoded plainly (64, 128, up to 256 while it stays
low), then the draft proposes again; `RAON_FALLBACK_BELOW` sets the level (0 = never pause). With the model in
memory, a call of several rows rounds differently in bfloat16 than one-row calls, so the answer can differ from plain
decoding where the top two logits are close (in float32 the two agree to 0.007). With the expert cache the draft
lowers quality more: all rows of a call use the cache as it was at the call's start, and on 56 held-out prompts the
draft picked tokens that the model in memory ranks more than 5 logits below its own choice 16 times with Qwen4
35B-A3B (plain decoding 7) and 5 times with Gemma 4 26B-A4B (plain 0); the cause is not established (see
[Quality](#quality-of-gemma-4-and-qwen4-moe-against-the-model-in-memory)). The draft adds 0.3–0.6 GB; its speed
depends on the prompt (see [Speed on M4 Max](#speed-of-gemma-4-and-qwen4-moe-on-m4-max) below). The two-stage head and reasoning effort steering are Raon-1 mini's. Chat templates, stop strings and the server work the same way. The next chat turn reuses the previous turn's KV cache. When
the template renders an earlier answer differently from how it was generated (Gemma 4 26B-A4B drops the empty thinking
block it puts after the generation prompt; thinking text is dropped from earlier turns), the cache is cut back to the
longest common token prefix and only the rest is processed. A cache that cannot be cut back (Qwen4 MoE's recurrent
state, Gemma 4's sliding window once a conversation passes 1,024 tokens) keeps a copy taken where the last user turn
ends, before the generation prompt; the next turn starts from that copy and processes only the earlier answer and the
new message. Raon-1 mini's template renders earlier answers back unchanged, so it keeps no copy.

| Family | Default package | Download | Model code |
| --- | --- | --- | --- |
| Gemma 4 | `mlx-community/gemma-4-26b-a4b-it-4bit` | 15.4 GB | mlx_lm `gemma4` |
| Qwen4 MoE | `mlx-community/Qwen4-35B-A3B-4bit-text` | 31.3 GB | vendored mlx-lm `qwen4_exp` ([vendor/README.md](vendor/README.md)) |

```bash
venv/bin/python generate.py --model mlx-community/gemma-4-26b-a4b-it-4bit
venv/bin/python generate.py --model mlx-community/gemma-4-26b-a4b-it-4bit --expert-cache-gb 8   # experts on SSD
venv/bin/python server.py --model mlx-community/Qwen4-35B-A3B-4bit-text --expert-cache-gb 8
venv/bin/python bench.py --model mlx-community/Qwen4-35B-A3B-4bit-text --runs turbo:8,turbo:8:draft --repeat 3
```

`generate.py`, `server.py` and `bench.py` take the same options for them ([Usage](docs/usage.md#gemma-4-and-qwen4-moe)).
`--thinking` (server: `chat_template_kwargs.enable_thinking`) switches thinking on through their chat template; the
thinking text is part of the answer.

#### Speed of Gemma 4 and Qwen4 MoE on M4 Max

| Model | Setting | Decode tok/s, general | Decode tok/s, structured | Prefill tok/s ~2K / ~8K | Time to first token ~2K / ~8K | Peak memory, 8K prompt (GB) |
|---|---|---:|---:|---:|---:|---:|
| Gemma 4 26B-A4B | in memory | 127.8 (127.4–128.2) | 128.4 (128.0–128.8) | 1638 / 1171 | 1.27 / 7.00 s | 19.5 (20.8) |
| Gemma 4 26B-A4B | in memory, `--draft` | 133.0 (132.7–133.2) (4.0 per call, 36% plain) | 142.3 (141.9–142.8) | 1603 / 1154 | 1.30 / 7.11 s | 20.0 (21.2) |
| Gemma 4 26B-A4B | 8 GiB expert cache | 121.1 (121.0–121.2) | 122.1 (122.0–122.3) | 1268 / 1030 | 1.69 / 8.01 s | 15.9 (16.7) |
| Gemma 4 26B-A4B | 8 GiB expert cache, `--draft` | 136.9 (136.5–137.2) (4.0 per call, 39% plain) | 143.3 (143.1–143.4) | 1242 / 1016 | 1.72 / 8.12 s | 16.4 (17.2) |
| Qwen4 35B-A3B | 8 GiB expert cache | 70.3 (68.9–71.7) | 71.9 (71.3–72.4) | 931 / 1202 | 2.25 / 6.87 s | 16.9 (17.6) |
| Qwen4 35B-A3B | 8 GiB expert cache, `--draft` | 97.2 (95.8–98.6) (4.9 per call, 35% plain) | 121.1 (120.4–121.8) | 952 / 1205 | 2.21 / 6.87 s | 17.5 (18.2) |
| Qwen4 35B-A3B | 8 GiB, `--resident-tables` | 76.3 (75.5–77.1) | 77.1 (76.2–78.0) | 909 / 1191 | 2.31 / 6.95 s | 28.8 (29.4) |
| Qwen4 35B-A3B | 8 GiB, `--resident-tables --draft` | 104.3 (104.1–104.6) (4.9 per call, 35% plain) | 126.0 (125.1–126.9) | 878 / 1165 | 2.39 / 7.11 s | 29.3 (30.0) |

Exclusive measurements on M4 Max (macOS 27.0.1, MLX 0.32.4, native expert reads built; no other GPU work; `bench.py`,
2026-12-09): the 32 general prompts and 8 structured
prompts of `bench_prompts.jsonl` and `bench_structured.jsonl`, each a new conversation with the model's chat template,
greedy, thinking off, up to 256 new tokens; the expert cache warm across prompts and the model files dropped from the OS
cache at the start. Three fresh processes per setting; the ranges are 95% intervals over them. Decode excludes the
first token. Prefill: generated lists of records of about 2,048 and 8,192 tokens, two of each per process. Peak memory:
MLX's peak during the 8K prompt, with macOS's peak process footprint in parentheses. Qwen4 35B-A3B fully in memory
(about 32 GB) was not measured: it does not fit the 28 GiB budget of an exclusive run on this Mac. The `--draft` rows'
decode numbers are from 2026-12-10 with the acceptance fallback (same prompts and method, no long prompts; tokens per
call count only drafted tokens, "plain" is the share decoded by the fallback); their prefill and memory columns are
from 2026-12-09 (the fallback does not change prefill). Repeats with a heavy process or another GPU user at their
start or end were run again.

Draft − plain decode tok/s (positive = the draft is faster; the same repeats paired, 95% intervals): Gemma 4 26B-A4B
in memory +5.1 (+4.9 to +5.4) on the general prompts and +13.9 (+13.5 to +14.3) on the structured ones; with the
8 GiB cache +15.7 (+15.4 to +16.1) and +21.3 (+21.0 to +21.5). Qwen4 35B-A3B with the 8 GiB cache +27.0 (+25.0 to
+28.9) and +49.0 (+48.5 to +49.4); with `--resident-tables` +27.6 (+26.5 to +28.7) and +48.5 (+47.9 to +49.0). Before
the acceptance fallback the draft made Gemma 4 slower (in memory −5.6 and −16.2). The draft still loses where it
accepts few tokens: Gemma 4 on KMMLU (−48 in memory, −37 with the cache; the answers are a few tokens, over before
the fallback can start), IFEval (−27, −15) and Korean instructions (−26, −15; 87% of their tokens decoded plainly),
Qwen4 on IFEval (−1 to −5). It gains most on code (Gemma 4 +45 to +59, Qwen4 +131 to +135). With the expert cache the
answers depend on earlier prompts (the cache is warm across them), so per-domain draft − plain numbers compare
answers that are not always the same text.

#### Quality of Gemma 4 and Qwen4 MoE against the model in memory

The same model fully in memory is the reference. Each setting answers 56 held-out prompts (32 short, 16 with thinking,
8 of about 4,000 tokens; greedy, 96 to 192 new tokens); the model in memory is then fed the setting's own tokens one
step at a time and compared at every token: top-1 = the share of tokens it would also have picked (lower is worse),
KL = KL(in memory || setting) (higher is worse). 95% intervals over prompts (bootstrap). M4 Max, 2026-12-10.

| Model | Setting | Top-1 | KL | Long prompts: top-1 / KL | Tokens the model in memory ranks more than 5 logits lower |
|---|---|---:|---:|---:|---:|
| Gemma 4 26B-A4B | 8 GiB expert cache | 0.9905 (0.9874–0.9935) | 0.0063 (0.0039–0.0092) | 0.9844 / 0.0213 | 0 |
| Gemma 4 26B-A4B | 8 GiB, `--draft` | 0.9854 (0.9800–0.9903) | 0.0120 (0.0047–0.0219) | 0.9674 / 0.0260 | 5 |
| Qwen4 35B-A3B | 8 GiB expert cache (tables on disk or in memory: same logits) | 0.9526 (0.9390–0.9650) | 0.0536 (0.0347–0.0773) | 0.9341 / 0.0686 | 7 |
| Qwen4 35B-A3B | 8 GiB, `--draft` | 0.9473 (0.9358–0.9588) | 0.0673 (0.0480–0.0884) | 0.9271 / 0.1171 | 16 |

So with an 8 GiB cache Qwen4 35B-A3B picks another token than the model in memory at about 1 step in 21, Gemma 4
26B-A4B at about 1 in 100; the first different token changes the rest of the answer. Draft − plain (same prompts):
Gemma 4 top-1 −0.0051 (−0.0092 to −0.0015; negative = the draft is worse), KL +0.0057 (−0.0009 to +0.0152); Qwen4
top-1 −0.0052 (−0.0140 to +0.0035), KL +0.0137 (−0.0048 to +0.0318). With the model in memory (measured before the
acceptance fallback was added) the draft had top-1 0.9967 (Gemma 4) and 0.9752 (Qwen4) and no misses that large:
its differences there are bfloat16 rounding of the multi-row call. Other cache sizes, 64 other prompts (bench and held-out, 96 new tokens; point estimates, the shipped
split): Gemma 4 4 GiB top-1 0.954 / KL 0.099, 6 GiB 0.973 / 0.043, 8 GiB 0.990 / 0.007, 10 GiB 0.993 / 0.004; Qwen4
4 GiB 0.886 / 0.319, 6 GiB 0.923 / 0.161, 8 GiB 0.941 / 0.097, 10 GiB 0.952 / 0.060.

### Experimental server batching

```sh
venv/bin/python server.py --experimental-batch --decode-concurrency 4
```

The server defaults to Batch 1. The flag groups compatible greedy requests up to the configured cap
and requires Raon-1 mini with the standard head and DFlash2 off. [Batch speed and quality by cache size](docs/batching.md)

### Decode optimizations

Raon Engine uses Metal kernels to batch recurrent and attention operations during DFlash2 verification
and reuse expert projections across verification rows. Single-token decoding also combines projections
to reduce GPU work. Kernel selection depends on operation shape and GPU capabilities.
[Decode options](docs/usage.md#faster-decoding)

## Choosing the cache size

- **Quality first:** Aim for **8 GiB or more**. At 8 GiB, GSM8K accuracy was close to the fully loaded reference.
  LiveCodeBench v6 showed a smaller observed gap at 8 GiB than at 7 GiB. At 6 GiB and below, code test pass rates
  were measurably lower in the tested settings.
- **16 GB Mac:** Start at **7 GiB**. Try 8 GiB if your typical requests fit comfortably. Switch back to 7 GiB if
  macOS starts swapping or generation slows sharply.

[Quality by cache size and confidence intervals](docs/expert-cache.md#quality) · [Memory and KV sizing](docs/expert-cache.md#memory-budget)

## Speed

| Mac | Settings | General decode | Structured decode | Peak footprint |
|---|---|---:|---:|---:|
| M1 Pro | 7 GiB, 2-bit head, DFlash2 off | 42.4 tok/s | 42.6 tok/s | 11.95 GB |
| M4 Pro | 7 GiB, 2-bit head + DFlash2 | 79.0 tok/s | 169.0 tok/s | 12.76 GB |
| M4 Max | 8 GiB, 2-bit head + DFlash2 | 132.1 tok/s | 307.3 tok/s | 14.01 GB |

All rows use Raon Engine, with five general and five structured prompts per Mac.
Each prompt used 3,760 input tokens and generated 300 tokens.

### M4 Max deployment comparison

![M4 Max decode speed and peak memory for Raon, Gemma, Qwen, and Inkling](docs/assets/m4-max-decode-comparison.png)

![Four-model replay of the same 300-token structured output task on M4 Max](docs/assets/m4-max-decode-replay.gif)

The GIF replays one Markdown-table prompt at the recorded token times. It starts at the first output token.
The values below summarize the five general and five structured prompts.

<details>
<summary>Exact results and test conditions</summary>

| Model | Deployment tested | General decode | Structured decode | Peak memory (GB) |
|---|---|---:|---:|---:|
| **Raon-1 mini** | **Raon Engine, 8 GiB expert cache, 2-bit head + DFlash2** | **132.1 tok/s** | **307.3 tok/s** | **14.01** |
| Gemma 4 26B-A4B IT | MLX NVFP4 + BF16 Assistant | 79.08 tok/s | 134.29 tok/s | 19.50 |
| Qwen3.6-35B-A3B | MLX NVFP4 + BF16 MTP | 103.63 tok/s | 119.66 tok/s | 25.68 |
| Inkling 2 Mini | Atomic Engine IQ2_M + DSpark Q8_0 | 31.48 tok/s | 96.84 tok/s | 9.84 (RSS) |

Each deployment used the same five general and five structured prompts, with 3,760 input tokens
using its own tokenizer and 300 output tokens. Decode excludes prefill and the wait for the first
token. Each row reports medians from one run. Memory is in decimal GB.
Raon, Gemma, and Qwen use macOS peak process footprint.
Inkling uses peak resident set size (RSS), a separate measure of memory resident in RAM.

</details>

[Per-Mac cache and option matrix](docs/mac-cache-matrix.md) ·
[Same-prompt comparison](docs/benchmarks.md#m4-max-same-prompt-results)

## Quality

In the Q4_K_M cache-quality evaluation, an 8 GiB expert cache scored **96.5%** on GSM8K and **77.1%** pass@1 on
LiveCodeBench v6. The internal Q4_K_M reference, with capacity for all experts, scored **96.1%**
and **79.2%**, respectively.

[Quality benchmarks by cache size](docs/quality-benchmarks.md) ·
[Cache sizes and confidence intervals](docs/expert-cache.md#quality)

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/decode-dark.svg">
  <img alt="Generating one token: router, expert cache hit or miss, background reads from the SSD" src="docs/decode-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/prompt-dark.svg">
  <img alt="Processing a prompt: cached experts computed in place, missing ones read 16 at a time" src="docs/prompt-light.svg" width="100%">
</picture>

- Raon-1 mini has 24 MoE layers with 128 routed experts each (6 used per token) plus a shared expert. The routed
  experts are 14.5 GB of the 18.4 GB model.
- They are read straight from the model's safetensors: one expert is six slices, read in parallel, each read covering
  whole 16 KiB pages so that macOS does not keep the experts in its file cache.
- Each layer keeps a fixed number of experts in memory, least recently used first out.
- **Decoding:** a token uses only cached experts. A routed expert that is not cached gets weight 0 and the others are
  scaled back to the original sum. After the token, the missing experts are read in the background and become usable
  one token later, at a fixed delay, so the output does not depend on SSD timing.
- **Prompts** use the exact experts. Cached experts are computed in place; missing ones are read 16 at a time into a
  small buffer while the next layer's likely experts are read ahead. The result has the same bits as computing the
  prompt on all experts at once.

## Limitations

- **Text only.** The server defaults to Batch 1. [Experimental batching](docs/usage.md#experimental-batching) is opt-in.
- **Other models are not optimized yet.** Gemma 4 and Qwen4 MoE use their MLX model code as it is; `--draft` uses
  public drafts as published (greedy requests only). It pauses where few proposals pass, but short answers end
  before it can (Gemma 4 on KMMLU stays slower with the draft). Their expert cache has per-layer plans only for the
  sizes measured above (the Gemma 4 4 GiB plan is not shown to be better than the even split) and an uncalibrated
  cache bonus. Raw completions of the
  instruction-tuned Gemma 4 package are poor (also with mlx_lm); use chat.
- **Not the original model token for token.** Dropping uncached experts trades quality for memory and speed: with
  an 8 GiB cache Gemma 4 26B-A4B picks another token than the model in memory at about 1 step in 100, Qwen4 35B-A3B
  at about 1 in 21 (more on long prompts and at smaller caches; [Quality](#quality-of-gemma-4-and-qwen4-moe-against-the-model-in-memory)).
  What is cached depends on earlier requests, so a repeated request on a warm cache can give another answer.
- **Head and draft after long prompts.** After an 8K-token prompt, `--two-stage-head` and `--draft` can give other
  tokens than plain decoding, also with the whole model in memory. Long contexts often have near-ties between the top
  two logits, and the 2-bit stage or the draft's checking kernels can break them the other way. Gemma 4 and Qwen4
  MoE with `--draft` can differ from plain decoding at such near-ties at any length; with `--expert-cache-gb` the
  draft also makes confident misses that plain decoding does not (Qwen4 35B-A3B 16 vs 7 on 56 prompts, Gemma 4
  26B-A4B 5 vs 0; cause not established, see Other models).
- **SSD speed matters.** Small caches and long prompts read more from the SSD.
- **A one-token call takes the decode path.** A new chat turn that adds a single token is processed with the decode
  rules.

## License

MIT, see [LICENSE](LICENSE). The model weights are distributed by KRAFTON under their own license on Hugging Face.

## Citation

```bibtex
@software{raon_engine_2026,
  title  = {Raon Engine: expert offloading for Raon-1 mini on Apple silicon},
  author = {{KRAFTON}},
  year   = {2026},
  url    = {https://github.com/krafton-ai/raon-engine}
}
```

## Acknowledgements

Built on [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple, and
the [Raon-1 mini](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) model by KRAFTON.
