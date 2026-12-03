# Quality benchmarks

[README](../README.md#quality) · [Cache-size differences and confidence intervals](expert-cache.md#quality)

The Raon quality runs used Q4_K_M weights and the expert-cache policies listed below. The internal
reference uses a cache large enough to hold all experts with the same weight format. The Raon-1 mini
model card reports results from its own evaluation setup. The Mac speed benchmarks also used a
separate test setup. [Raon-1 mini model card](https://huggingface.co/KRAFTON/Raon-1-mini)

## Math reasoning

Raon rows use the layer-wise slot allocation shipped as the default `--cache-split plan`.

| Raon-1 mini configuration | MATH-500 accuracy | AIME 2026 accuracy |
|---|---:|---:|
| 4 GiB layer-wise cache | 96.8% | 91.7% |
| 6 GiB layer-wise cache | 98.4% | 94.2% |
| 8 GiB layer-wise cache | 98.2% | 92.5% |

MATH-500 used the 500-question test set, reasoning enabled, one answer per question and a 32,768-token
generation cap. AIME 2026 used all 30 questions from Parts I and II without tools, with four answers per
question. The 4 GiB AIME result is 110 correct out of 120 answers.

## GSM8K and LiveCodeBench v6 by expert-cache size

| Raon-1 mini configuration | GSM8K accuracy | LiveCodeBench v6 pass@1 |
|---|---:|---:|
| All-expert capacity reference | 96.1% | 79.2% |
| 8 GiB | 96.5% | 77.1% |
| 7 GiB | 95.4% | 74.3% |
| 6 GiB | 95.0% | 71.0% |
| 5 GiB | 93.0% | 66.3% |
| 4 GiB | 87.0% | 48.8% |

The measured cache sizes used layer-wise allocation. All Raon configurations used the same 1,000 GSM8K
test questions and the same 175 LiveCodeBench v6 questions
released from January through April 2025. LiveCodeBench used three independently scored solutions per
question.
[GSM8K dataset](https://github.com/openai/grade-school-math#dataset-details) ·
[LiveCodeBench dataset versions](https://github.com/LiveCodeBench/LiveCodeBench#dataset-versions)

## Knowledge and instruction following by expert-cache size

| Raon-1 mini configuration | MMLU-Pro accuracy | KMMLU accuracy | IFBench prompt-level strict |
|---|---:|---:|---:|
| All-expert capacity reference | 82.9% | 73.1% | 82.9% |
| 10 GiB layer-wise | — | — | 83.2% |
| 9 GiB layer-wise | — | — | 81.3% |
| 8 GiB layer-wise | 82.9% | 69.6% | 80.6% |
| 7 GiB layer-wise | — | — | 76.0% |
| 6 GiB layer-wise | 81.1% | 70.1% | 71.1% |
| 5 GiB layer-wise | — | — | 67.7% |
| 4 GiB layer-wise | 82.7% | 70.2% | 59.6% |

MMLU-Pro and KMMLU each used a fixed 1,000-question subset. The KMMLU reference is the matched single
run. IFBench used 300 prompts with three generations per prompt and counted a response as correct when it
satisfied every instruction under strict scoring. A dash means a score is unavailable for this table's
policy and protocol.
