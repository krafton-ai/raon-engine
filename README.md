# Raon Engine

**Run models fast on Apple silicon with less memory.**

Raon Engine currently supports Raon-1 mini. It keeps expert weights on SSD, caches the ones it needs most,
and reads missing experts in the background during generation.

![license: MIT](https://img.shields.io/badge/license-MIT-blue) ![platform: Apple silicon](https://img.shields.io/badge/platform-Apple%20silicon%20macOS-lightgrey) ![python: 3.13](https://img.shields.io/badge/python-3.13-blue) ![MLX](https://img.shields.io/badge/MLX-0.32.4-orange)

[Quick start](#quick-start) · [Choosing the cache size](#choosing-the-cache-size) · [Speed by Mac](#speed) · [Quality](#quality) · [Usage](docs/usage.md)

**On M4 Max, Raon Engine measured 307.3 tok/s on structured prompts and 132.1 tok/s on general prompts
at 14.01 GB peak process footprint, using an 8 GiB expert cache, the 2-bit output head and DFlash2.**

In the Q4_K_M cache-quality evaluation, the 8 GiB score minus the all-expert reference was **+0.4 percentage points** on
GSM8K and **−2.1 points** on LiveCodeBench v6.
[Speed benchmark](#m4-max-deployment-comparison) ·
[Quality benchmarks](docs/quality-benchmarks.md)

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

`--model` also takes Gemma 4 and Qwen4 MoE packages (a Hugging Face repo id or a local folder). The family is read from
the package's `config.json`. By default these models run fully in memory with their MLX model code. With
`--expert-cache-gb`, Gemma 4 26B-A4B and Qwen4 MoE keep their routed experts on the SSD with an expert cache of that
size, as Raon-1 mini does (experimental). Any size from 8 experts per layer up to all experts works (12.0 GiB of
experts for Gemma 4 26B-A4B, 16.9 GiB for Qwen4 35B-A3B); the slots are spread evenly over the layers (no per-layer
plans yet), prompts go through a buffer of all experts of a layer (`--prompt-mode scratch`) and leave the experts of
their last tokens in the cache (so the answer does not start on the previous answer's experts), and the cache
bonus is a fixed value on the router's logits that is not yet calibrated against quality. With the expert cache,
Qwen4 MoE also reads its token embedding and its n-gram PLE tables (16 hash tables in layer 1, 10.7 GiB) from the
model files row by row: each call hashes its tokens' n-grams on the CPU and reads only those rows, with the same
outputs as the tables in memory. A step's rows need its token on the CPU, so the next decode step cannot be submitted
before the CPU has read the current token; `--resident-tables` keeps the tables in memory (11.0 GiB more) and allows
the decode pipeline below. Gemma 4's token embedding is also its output head, so it stays in memory. Plain decoding
of these models builds and submits the next token's step from the current token while it is still on the GPU, then
reads it, so the GPU does not wait for Python between tokens. The tokens and logits are the same as without it; a step
built ahead of a stop is undone, so the caches end as without it. Measured decode gain (M4 Max, not an exclusive
speed test): Gemma 4 26B-A4B in memory 109 → 128 tok/s, with an 8 GiB expert cache 114 → 121; Qwen4 35B-A3B in
memory 68 → 75, with an 8 GiB expert cache and `--resident-tables` 68 → 70. With the tables on disk it is off (no
gain measured: the step waits for the token there anyway). `RAON_PLAIN_PIPELINE=0` turns it off.

`--draft` uses a public draft for these models, downloaded on first use at a pinned revision: z-lab's DFlash draft for
Gemma 4 26B-A4B (`z-lab/gemma-4-26B-A4B-it-DFlash`) and RadixArk's DFlash2 draft for Qwen4 35B-A3B
(`RadixArk/Qwen4-35B-A3B-Dflash2`); their linear layers are quantized to 4 bits at load (a bfloat16 draft accepted no
more tokens). The draft reads the hidden states of a few of the model's layers and proposes a block of tokens; the
model checks the first 4 (Gemma 4) or 7 (Qwen4) of them in one call and keeps its own tokens up to the first
mismatch. Greedy requests only: a sampled request decodes plainly. The rows after the kept ones are taken back out
exactly: the KV caches are cut (a sliding window's arrays too), Qwen4's recurrent states are recomputed for the kept
rows from the state before the call, its n-gram cache is rebuilt from the kept token ids, and the expert cache
accounts only the kept rows' experts (the logits and caches after a call do not depend on the rejected rows). A call
of several rows rounds differently in bfloat16 than one-row calls, so the answer can differ from plain decoding where
the top two logits are close (in float32 the two agree to 0.007). With the expert cache, all rows of a call use the
cache as it was at the call's start. Measured decode (M4 Max, 8 prompts × 128 tokens twice, draft on − off, not an
exclusive speed test): Gemma 4 26B-A4B in memory 128 → 148 tok/s (3.8 tokens per call), with an 8 GiB expert cache
121 → 149; Qwen4 35B-A3B in memory 75 → 130 (4.6 tokens per call), with an 8 GiB expert cache and the tables on disk
69 → 131. The draft adds 0.3–0.5 GB. The two-stage head and reasoning effort steering are Raon-1 mini's. Chat templates, stop strings and the server work the same way. The next chat turn reuses the previous turn's KV cache. When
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
```

### Experimental server batching

```sh
venv/bin/python server.py --experimental-batch --decode-concurrency 4
```

The server defaults to Batch 1. The flag groups compatible greedy requests up to the configured cap
and requires the standard head with DFlash2 off. [Batch speed and quality by cache size](docs/batching.md)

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
  public drafts as published (greedy requests only). Their expert cache has no per-layer plans and an uncalibrated
  cache bonus.
- **Not the original model token for token.** Dropping uncached experts trades a small quality risk for speed. What
  is cached depends on earlier requests, so a repeated request on a warm cache can give another answer.
- **Head and draft after long prompts.** After an 8K-token prompt, `--two-stage-head` and `--draft` can give other
  tokens than plain decoding, also with the whole model in memory. Long contexts often have near-ties between the top
  two logits, and the 2-bit stage or the draft's checking kernels can break them the other way. Gemma 4 and Qwen4
  MoE with `--draft` can differ from plain decoding at such near-ties at any length (see Other models).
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
