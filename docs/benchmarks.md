# Raon Engine benchmarks

[README](../README.md#speed) · [Raon cache and option matrix](mac-cache-matrix.md) · [Expert cache and memory](expert-cache.md)

[Experimental batch speed and quality by cache size](batching.md)

## Raon Engine optimization validation

Raon Engine [`4667c3f`](https://github.com/krafton-ai/raon-engine/commit/4667c3fc229f0e8bd621dfe93d1398adde028ad2)
ports the portable Metal decode paths from Raon Turbo. See the [decode flags and defaults](usage.md#faster-decoding).

The original M4 Max port comparison used an earlier Raon-1 mini model runtime, disk-backed embeddings,
an 8 GiB expert cache, the 2-bit output head, DFlash2 with a 0.25 GB prompt buffer
(`--prompt-cache-gb 0.25`), and an 8,192-token prefill chunk. The medians below come from one greedy
run per engine on the same five general and five structured prompts, each with 3,760 input tokens
and 300 output tokens. Peak footprint is the maximum macOS process footprint during the greedy
workload, in decimal GB.

| Deployment | General (tok/s) | Structured (tok/s) | Peak footprint (GB) |
| --- | ---: | ---: | ---: |
| Raon Engine `4667c3f` | 136.53 | 312.42 | 13.91 |
| Raon Turbo `268a502` | 136.43 | 312.25 | 14.00 |

All ten greedy outputs matched Raon Turbo token for token, as did a seeded sampled response to
one of the structured prompts. On the merged Raon Engine commit, the HTTP checks covered three
plain greedy and three DFlash2 greedy requests, sampling, streaming, and eight batched responses
in groups of 2, 4, and 2. The batched responses and the subsequent single request matched the
previous Raon Engine commit (`ed4d6b4`) in the corresponding modes.

## Same-prompt comparison across Macs

[M1 Pro](#m1-pro-same-prompt-results) · [M4 Pro](#m4-pro-same-prompt-results) · [M4 Max](#m4-max-same-prompt-results)

Each deployment used the same five general and five structured prompts, with 3,760 input tokens under
its own tokenizer and template and exactly 300 generated tokens. Decode starts at the first output token.
The Raon Engine `d18dad8` rows use the pinned Raon-1 mini MLX revision
`f4b4a36ab4e72fa29fdad69e08bd27309bf52fcf` and report medians from one run per Mac. The runs used
the 2-bit head, disk-backed embeddings, an 8,192-token prefill chunk and a 0.25 GB DFlash2 prompt
buffer where enabled. The other models report medians from one archived run per configuration.

Runtime traces showed the single-token Metal path on M1 Pro and the compiled DFlash2 verifier with
fused expert kernels for 2–8 rows on both M4 Pro and M4 Max. M4 Pro recorded 279 MiB of system-wide
swap writes during its run. M1 Pro and M4 Max recorded zero.

Memory is in decimal GB. The Raon Engine `d18dad8` rows report macOS peak process footprint.
The historical rows use the larger of peak resident set size (RSS) and peak footprint when both
are available. Raon Turbo reports the highest value across its three historical runs.

### M1 Pro same-prompt results

| Model | Deployment | General (tok/s) | Structured (tok/s) | Peak memory (GB) |
| --- | --- | ---: | ---: | ---: |
| Raon-1 mini · Raon Turbo `fb5d0ad` | 7 GiB cache, standard head, DFlash2 off | 39.0 ± 0.2 | 39.2 ± 0.1 | 11.76 |
| Raon-1 mini · Raon Engine `d18dad8` | 7 GiB cache, 2-bit head, DFlash2 off | 42.39 | 42.60 | 11.95 |
| Gemma 4 26B-A4B IT | llama.cpp Metal UD-IQ2_XXS, draft off | 24.79 | 24.82 | 8.49 |
| Qwen3.6-35B-A3B | llama.cpp Metal IQ2_XS, draft off | 35.12 | 35.38 | 9.43 |
| Inkling 2 Mini | Atomic Engine IQ2_M + DSpark Q8_0 | 8.28 | 29.06 | 9.78 |

### M4 Pro same-prompt results

| Model | Deployment | General (tok/s) | Structured (tok/s) | Peak memory (GB) |
| --- | --- | ---: | ---: | ---: |
| Raon-1 mini · Raon Engine `d18dad8` | 7 GiB cache, 2-bit head, DFlash2 on | 78.96 | 168.99 | 12.76 |
| Gemma 4 26B-A4B IT | llama.cpp Metal UD-IQ2_XXS, draft off | 54.38 | 54.54 | 10.17 |
| Gemma 4 26B-A4B IT | llama.cpp Metal UD-IQ3_S, draft off | 52.17 | 52.38 | 11.51 |
| Qwen3.6-35B-A3B | llama.cpp Metal IQ2_XS, draft off | 60.48 | 60.48 | 11.70 |
| Inkling 2 Mini | Atomic Engine IQ2_M + DSpark Q8_0 | 19.91 | 62.78 | 9.92 |

### M4 Max same-prompt results

| Model | Deployment | General (tok/s) | Structured (tok/s) | Peak memory (GB) |
| --- | --- | ---: | ---: | ---: |
| Raon-1 mini · Raon Engine `d18dad8` | 8 GiB cache, 2-bit head, DFlash2 on | 132.12 | 307.32 | 14.01 |
| Raon-1 mini · Raon Turbo `fb5d0ad` | 8 GiB cache, 2-bit head, DFlash2 on | 121.2 ± 0.2 | 273.5 ± 2.3 | 14.74 |
| Raon-1 mini · Raon Turbo `fb5d0ad` | 10 GiB cache, 2-bit head, DFlash2 on | 122.4 ± 0.0 | 275.7 ± 0.9 | 16.98 |
| Gemma 4 26B-A4B IT | MLX NVFP4 + BF16 Assistant | 79.08 | 134.29 | 19.50 |
| Qwen3.6-35B-A3B | MLX NVFP4 + BF16 MTP | 103.63 | 119.66 | 25.68 |
| Qwen3.6-35B-A3B | llama.cpp Metal IQ2_XS, draft off | 95.98 | 95.04 | 11.90 |
| Inkling 2 Mini | Atomic Engine IQ2_M + DSpark Q8_0 | 31.48 | 96.84 | 9.84 |

<details>
<summary>Model settings and prompt archive</summary>

Qwen IQ2_XS used the same GGUF across all three Macs (SHA-256
`a873df6cd354f49c87d4ab0382d5301b3fe9bb16ba68577a70efe6a57a2bd23d`), with full Metal offload,
4,096-token context, Q4_0 K/V cache and Flash Attention. The prompt archive has SHA-256
`053faf7207aaf6c8d2798f9da34e9c8b93a1a9ebf6031775e55f200a3720cf7a`.

</details>

### M4 Max cache and DFlash2 settings on the 300-token workload

All four configurations use the 2-bit head on Raon Turbo `fb5d0ad`.

| Expert cache | DFlash2 | General (tok/s) | Structured (tok/s) | Peak footprint (GB) |
| --- | --- | ---: | ---: | ---: |
| 7 GiB | Off | 123.5 ± 0.4 | 124.9 ± 0.6 | 12.18 |
| 7 GiB | On | 121.0 ± 1.1 | 274.0 ± 1.9 | 13.67 |
| 8 GiB | Off | 125.2 ± 0.1 | 125.9 ± 0.2 | 13.15 |
| 8 GiB | On | 121.2 ± 0.2 | 273.5 ± 2.3 | 14.74 |
