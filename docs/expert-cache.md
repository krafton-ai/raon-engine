# Expert cache guide

[Back to the README](../README.md#choosing-the-cache-size)

## Memory budget

**Start at 7 GiB on a 16 GB MacBook.** On M1 Pro, 7 GiB with the 2-bit head and DFlash2 off
completed the full 300-token workload in all three runs. Swap-outs increased in some 7 GiB
settings and every 8–10 GiB attempt. Try 8 GiB when macOS shows low memory pressure and swap stays
stable during your own requests.

> Peak engine memory ≈ expert cache + other model weights + prompt and KV buffers + optional head and draft.

Cache sizes use GiB. macOS peak process footprint uses decimal GB. In the 3,760-input/300-output
M4 Max Raon Engine benchmark with the 2-bit head and DFlash2, the peak was **13.91 GB** at 8 GiB.
[Raon Engine measurements](benchmarks.md#raon-engine-optimization-validation).
In the earlier Raon Turbo benchmark with DFlash2 off, the peaks were **12.18 GB** at 7 GiB and
**13.15 GB** at 8 GiB. With DFlash2 on, the peaks were **13.67 GB** and **14.74 GB**, respectively.
[Memory measurements](benchmarks.md#m4-max-cache-and-dflash2-settings-on-the-300-token-workload) ·
[Per-Mac cache matrix](mac-cache-matrix.md)

## KV cache and recurrent state

Expert cache holds model weights. The conversation also holds the context needed to generate its next token.
For batch 1 on the default unquantized KV path, the seven MLA layers store a BF16 latent and a shared
position key, with 512 and 64 elements per token respectively. The payload across all seven layers is
**7.875 KiB per token of capacity**. The released model grows the buffers in steps of 16,384 token slots.

| Context stored | MLA KV capacity example | MLA KV tensor bytes | RDA recurrent and convolution state |
|---:|---:|---:|---:|
| 4,096 tokens | 16,384 slots | 126 MiB | ≈46.6 MiB |
| 8,192 tokens | 16,384 slots | 126 MiB | ≈46.6 MiB |
| 16,384 tokens | 16,384 slots | 126 MiB | ≈46.6 MiB |
| 32,768 tokens | 32,768 slots | 252 MiB | ≈46.6 MiB |

These are tensor-size calculations at the shown capacities for one sequence. The next token can trigger
another allocation at a capacity boundary, and chunks that cross a boundary can change how buffers grow.
RDA's 18 linear-attention layers hold an FP32 running state and a short BF16 convolution history.
The state size stays roughly constant with context length. Temporary prefill tensors,
allocator buffers, model weights and any DFlash2 state are additional. The two-stage head's weights
are included in the memory configurations above.

## Quality

**8 GiB had the smallest observed gap from the fully loaded reference on both benchmarks** among the cache
sizes tested. Coding pass rates fell more sharply than math accuracy as the cache shrank.

| Expert cache | GSM8K accuracy Δ [95% CI] | LiveCodeBench v6 pass@1 Δ [95% CI] |
|---:|---:|---:|
| 8 GiB | +0.4 pp [−0.6, +1.4] | −2.1 pp [−5.3, +1.1] |
| 7 GiB | −0.7 pp [−1.8, +0.4] | −5.0 pp [−8.6, −1.5] |
| 6 GiB | −1.1 pp [−2.3, +0.1] | −8.2 pp [−11.8, −4.6] |
| 5 GiB | −3.1 pp [−4.5, −1.7] | −13.0 pp [−17.0, −9.0] |
| 4 GiB | −9.1 pp [−11.2, −7.1] | −30.5 pp [−35.6, −25.3] |

Each Δ is **cache score − all-expert capacity reference score**, in percentage points (pp). Both use Q4_K_M
weights. Negative values mean the smaller-cache configuration performed worse. Every configuration used the same 1,000 GSM8K questions and the
same 175 LiveCodeBench v6 questions. LiveCodeBench used three generations per question. The paired intervals
resample questions. The Mac speed tests used a separate setup. See [Quality benchmarks](quality-benchmarks.md)
for absolute scores by cache size.

- **Math:** At 6 GiB the observed GSM8K gap was 1.1 points and the interval included zero. At 4 GiB the gap was
  9.1 points and the interval was entirely below zero.
- **Coding:** LiveCodeBench v6 scores each generated solution against test cases. Increasing the cache from 5 to
  7 GiB improved pass@1 by **+8.0 pp** (7 GiB − 5 GiB, paired 95% CI **+4.2 to +11.8 pp**). At 8 GiB the
  observed gap from the fully loaded reference was 2.1 points, with the interval spanning a 5.3-point drop to
  a 1.1-point increase.
- **Choosing 7 or 8 GiB:** Start at 7 GiB on a 16 GB Mac for memory headroom. Prefer 8 GiB when you have room,
  particularly for coding. The 8 GiB intervals still permit some quality loss.

## Slots per MoE layer

One slot stores one routed expert. The default `--cache-split plan` uses the fixed allocations in
[`adapters/raon.py`](../adapters/raon.py#L20), with extra slots in layers where missed experts have
higher routing weights on the planning prompts. Each MoE layer has 128 routed experts.
Positions below index the **24 MoE layers** in order, starting at 0. With `--cache-split even`,
the same total is spread across the layers, with any remainder assigned to the earliest positions.

| MoE layer position | 4 GiB | 5 GiB | 6 GiB | 7 GiB | 8 GiB | 9 GiB | 10 GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 48 | 64 | 72 | 80 | 80 | 96 | 112 |
| 1 | 64 | 72 | 80 | 96 | 96 | 96 | 112 |
| 2 | 64 | 72 | 80 | 96 | 99 | 112 | 112 |
| 3 | 72 | 80 | 96 | 96 | 112 | 112 | 112 |
| 4 | 44 | 56 | 64 | 72 | 80 | 96 | 96 |
| 5 | 40 | 56 | 64 | 72 | 80 | 96 | 96 |
| 6 | 40 | 56 | 64 | 72 | 80 | 96 | 96 |
| 7 | 32 | 44 | 54 | 56 | 72 | 80 | 96 |
| 8 | 36 | 44 | 56 | 64 | 80 | 96 | 96 |
| 9 | 24 | 32 | 44 | 48 | 56 | 64 | 80 |
| 10 | 32 | 36 | 48 | 56 | 64 | 80 | 96 |
| 11 | 40 | 48 | 56 | 64 | 72 | 88 | 96 |
| 12 | 32 | 40 | 48 | 64 | 72 | 80 | 80 |
| 13 | 32 | 40 | 48 | 64 | 72 | 80 | 92 |
| 14 | 33 | 44 | 48 | 56 | 72 | 80 | 96 |
| 15 | 40 | 48 | 64 | 72 | 80 | 96 | 96 |
| 16 | 32 | 44 | 56 | 64 | 80 | 80 | 96 |
| 17 | 24 | 32 | 40 | 48 | 56 | 72 | 80 |
| 18 | 28 | 36 | 48 | 56 | 72 | 80 | 96 |
| 19 | 28 | 36 | 48 | 56 | 64 | 72 | 80 |
| 20 | 28 | 34 | 44 | 56 | 64 | 64 | 80 |
| 21 | 28 | 36 | 44 | 56 | 72 | 80 | 96 |
| 22 | 32 | 44 | 48 | 64 | 72 | 80 | 96 |
| 23 | 40 | 48 | 56 | 71 | 80 | 80 | 96 |
| **Total** | **913** | **1,142** | **1,370** | **1,599** | **1,827** | **2,056** | **2,284** |

**Routing bonus.** During decoding, already-cached experts receive a selection-score bonus. For this model,
the defaults are 0.2 at 4–5 GiB and 0.1 at 6–10 GiB.
