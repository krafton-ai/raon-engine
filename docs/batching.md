# Experimental HTTP batching

[Server options](usage.md#experimental-batching) · [Other speed benchmarks](benchmarks.md) · [Other quality benchmarks](quality-benchmarks.md)

Experimental batching is off by default. Start the server with the standard head and DFlash2 disabled:

```sh
venv/bin/python server.py --model KRAFTON/Raon-1-mini-mlx --expert-cache-gb 8 --experimental-batch --decode-concurrency 4
```

The worker collects compatible requests for up to 10 ms. The cap accepts 1–8 and defaults to 8. A cap of 1 runs requests sequentially.
Eligible requests use greedy decoding, equal tokenized prompt lengths, the server's default reasoning
effort and no custom stop strings. Other requests use the single-request path. No request joins a running
batch, but a request leaves it as soon as it finishes or is cancelled, so later steps decode only the remaining
requests (the last one alone). Each request has its own conversation state, and the batch shares the expert cache.
The speed and quality tables below were measured before finished requests left the batch.

## Speed by cache size

Aggregate output tokens per second on M4 Max during the 912-question GSM8K evaluation.
Each cell sums completion tokens and divides by the sum of the 15 shard durations. Shard duration
is reconstructed from the creation time of the process output file to its last write. This includes
model startup, prefill, decode and writing each result, and excludes time spent waiting for the device
between shards. Output lengths can differ across batch sizes. These are quality-run throughput estimates
under normal filesystem caching. Both speed tables use direct local engine calls. Dedicated decode
measurements follow separately.

| Expert cache | Batch 1 | Batch 2 | Batch 4 | Batch 8 |
|---|---:|---:|---:|---:|
| 4 GiB | 46.62 | 65.10 | 82.76 | 87.82 |
| 5 GiB | 51.20 | 74.30 | 100.19 | 118.20 |
| 6 GiB | 55.24 | 76.87 | 97.18 | 106.47 |
| 7 GiB | 61.86 | 87.61 | 114.63 | 128.89 |
| 8 GiB | 67.28 | 96.72 | 123.52 | 137.78 |
| 9 GiB | 72.34 | 103.05 | 132.69 | 145.41 |
| 10 GiB | 78.26 | 110.07 | 139.65 | 150.06 |

### Decode-only measurement at 8 GiB

M4 Max, standard head and DFlash2 off. Each configuration processed the same eight 2,048-token
prefixes and generated 96 tokens per request. Decode timing excludes prefill and the first generated
token. Values are means over three runs. Peak memory is the larger of peak RSS and macOS peak
footprint in each run, averaged across runs, in decimal GB.

| Batch | Aggregate decode (tok/s) | Per-request decode (tok/s) | Peak memory (GB) |
|---:|---:|---:|---:|
| 1 | 110.07 | 110.07 | 12.02 |
| 2 | 170.09 | 85.04 | 12.79 |
| 4 | 237.51 | 59.38 | 13.40 |
| 8 | 282.04 | 35.25 | 14.58 |

## GSM8K quality by cache and batch size

Each configuration generated answers for the same 912 questions in 114 equal-length groups of eight,
excluding the 120 questions used in earlier pilots. Every arm used the layer-wise cache plan, greedy
decoding, the standard head, DFlash2 off and a 512-token generation cap. Each shard started a fresh
process. Answers were scored by numeric agreement with the reference. Inputs come from the
[GSM8K test set](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl).

| Expert cache | Batch 1 | Batch 2 | Batch 4 | Batch 8 |
|---|---:|---:|---:|---:|
| 4 GiB | 825/912 | 831/912 | 819/912 | 807/912 |
| 5 GiB | 839/912 | 844/912 | 842/912 | 838/912 |
| 6 GiB | 848/912 | 846/912 | 832/912 | 847/912 |
| 7 GiB | 846/912 | 848/912 | 848/912 | 844/912 |
| 8 GiB | 851/912 | 852/912 | 856/912 | 850/912 |
| 9 GiB | 855/912 | 848/912 | 860/912 | 856/912 |
| 10 GiB | 853/912 | 857/912 | 855/912 | 858/912 |

### Differences from Batch 1 at the same cache size

Negative values mean lower accuracy. The 95% confidence intervals resample the groups of eight
and are unadjusted for multiple comparisons. The two rightmost columns count questions that switched
correctness. The evaluation covers short math prompts and fixed-length batching.

| Expert cache | Comparison | Accuracy difference (%p) | 95% CI (%p) | Newly wrong | Newly correct |
|---|---|---:|---|---:|---:|
| 4 GiB | Batch 2 − Batch 1 | +0.66 | [-1.32, +2.52] | 36 | 42 |
| 4 GiB | Batch 4 − Batch 1 | -0.66 | [-2.63, +1.32] | 47 | 41 |
| 4 GiB | Batch 8 − Batch 1 | -1.97 | [-3.84, -0.11] | 54 | 36 |
| 5 GiB | Batch 2 − Batch 1 | +0.55 | [-0.66, +1.75] | 19 | 24 |
| 5 GiB | Batch 4 − Batch 1 | +0.33 | [-1.21, +1.86] | 24 | 27 |
| 5 GiB | Batch 8 − Batch 1 | -0.11 | [-1.64, +1.54] | 26 | 25 |
| 6 GiB | Batch 2 − Batch 1 | -0.22 | [-1.54, +0.99] | 19 | 17 |
| 6 GiB | Batch 4 − Batch 1 | -1.75 | [-3.07, -0.55] | 28 | 12 |
| 6 GiB | Batch 8 − Batch 1 | -0.11 | [-1.64, +1.54] | 24 | 23 |
| 7 GiB | Batch 2 − Batch 1 | +0.22 | [-1.10, +1.54] | 16 | 18 |
| 7 GiB | Batch 4 − Batch 1 | +0.22 | [-0.99, +1.54] | 16 | 18 |
| 7 GiB | Batch 8 − Batch 1 | -0.22 | [-1.64, +1.21] | 22 | 20 |
| 8 GiB | Batch 2 − Batch 1 | +0.11 | [-0.88, +1.10] | 12 | 13 |
| 8 GiB | Batch 4 − Batch 1 | +0.55 | [-0.55, +1.64] | 10 | 15 |
| 8 GiB | Batch 8 − Batch 1 | -0.11 | [-1.21, +1.10] | 16 | 15 |
| 9 GiB | Batch 2 − Batch 1 | -0.77 | [-1.75, +0.11] | 14 | 7 |
| 9 GiB | Batch 4 − Batch 1 | +0.55 | [-0.22, +1.32] | 5 | 10 |
| 9 GiB | Batch 8 − Batch 1 | +0.11 | [-0.99, +1.21] | 11 | 12 |
| 10 GiB | Batch 2 − Batch 1 | +0.44 | [-0.44, +1.32] | 9 | 13 |
| 10 GiB | Batch 4 − Batch 1 | +0.22 | [-0.66, +1.10] | 8 | 10 |
| 10 GiB | Batch 8 − Batch 1 | +0.55 | [-0.33, +1.43] | 7 | 12 |
