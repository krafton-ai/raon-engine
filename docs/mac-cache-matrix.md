# Raon Engine cache and decode benchmarks

[Comparison models](benchmarks.md) · [Cache guide](expert-cache.md)

[M1 Pro](#m1-pro) · [M4 Pro](#m4-pro) · [M4 Max](#m4-max) · [Protocol](#protocol)

## Protocol

Raon-1 mini MLX on public Raon Turbo `fb5d0ad`. Each tested configuration was attempted three times on
the same five general and five structured prompts. Greedy decoding used 3,760 input tokens, an 8,192-token
prefill chunk and a 1.0 GB DFlash2 prompt buffer. The output cap was 300 tokens.

Numeric results require all 30 responses to reach 300 tokens. Decode rates are the means of the three
run medians ± 95% confidence intervals. Timing excludes prefill and first-token wait. Peak footprint
is the largest macOS process peak across the three runs, in decimal GB. Dashes indicate incomplete
coverage. The 300-token column counts verified full-length responses across all three attempts.

## M1 Pro

The table covers 4–7 GiB. macOS swap-outs increased in all 36 attempts at 8–10 GiB.
Some 6–7 GiB settings also timed out. Swap counts include attempts that timed out.

| Cache (GiB) | 2-bit head | DFlash2 | General (tok/s) | Structured (tok/s) | Peak footprint (GB) | 300-token responses | Swap observed |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | Off | Off | 38.6 ± 0.2 | 39.4 ± 0.1 | 8.52 | 30/30 | 0/3 |
| 4 | Off | On | 35.5 ± 0.1 | 46.7 ± 1.6 | 9.98 | 30/30 | 0/3 |
| 4 | On | Off | 41.5 ± 0.3 | 42.5 ± 0.1 | 8.74 | 30/30 | 0/3 |
| 4 | On | On | 37.9 ± 0.1 | 46.5 ± 1.4 | 10.13 | 30/30 | 0/3 |
| 5 | Off | Off | 38.9 ± 0.1 | 39.4 ± 0.0 | 9.63 | 30/30 | 0/3 |
| 5 | Off | On | — | — | — | 27/30 | 1/3 |
| 5 | On | Off | 41.9 ± 0.2 | 42.5 ± 0.1 | 9.83 | 30/30 | 0/3 |
| 5 | On | On | — | — | — | 27/30 | 3/3 |
| 6 | Off | Off | 38.8 ± 0.1 | 39.2 ± 0.1 | 10.66 | 30/30 | 1/3 |
| 6 | Off | On | 34.8 ± 1.6 | 46.4 ± 3.1 | 12.07 | 30/30 | 3/3 |
| 6 | On | Off | 41.8 ± 0.1 | 42.3 ± 0.0 | 10.89 | 30/30 | 0/3 |
| 6 | On | On | — | — | — | 20/30 | 3/3 |
| 7 | Off | Off | 39.0 ± 0.2 | 39.2 ± 0.1 | 11.76 | 30/30 | 2/3 |
| 7 | Off | On | — | — | — | 10/30 | 3/3 |
| 7 | On | Off | 42.0 ± 0.0 | 42.4 ± 0.0 | 11.95 | 30/30 | 3/3 |
| 7 | On | On | — | — | — | 10/30 | 3/3 |

## M4 Pro

| Cache (GiB) | 2-bit head | DFlash2 | General (tok/s) | Structured (tok/s) | Peak footprint (GB) | 300-token responses |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 4 | Off | Off | — | — | — | 27/30 |
| 4 | Off | On | — | — | — | 24/30 |
| 4 | On | Off | — | — | — | 27/30 |
| 4 | On | On | — | — | — | 24/30 |
| 5 | Off | Off | 67.0 ± 1.2 | 68.9 ± 3.3 | 9.62 | 30/30 |
| 5 | Off | On | — | — | — | 27/30 |
| 5 | On | Off | 76.1 ± 0.5 | 79.5 ± 1.1 | 9.84 | 30/30 |
| 5 | On | On | — | — | — | 27/30 |
| 6 | Off | Off | 67.0 ± 0.4 | 68.8 ± 0.6 | 10.70 | 30/30 |
| 6 | Off | On | 65.1 ± 0.4 | 146.7 ± 3.1 | 12.20 | 30/30 |
| 6 | On | Off | 76.4 ± 0.6 | 78.8 ± 0.7 | 10.91 | 30/30 |
| 6 | On | On | 72.5 ± 2.3 | 148.0 ± 2.6 | 12.41 | 30/30 |
| 7 | Off | Off | 66.6 ± 8.8 | 68.5 ± 3.9 | 11.81 | 30/30 |
| 7 | Off | On | 65.8 ± 3.5 | 143.8 ± 13.1 | 13.26 | 30/30 |
| 7 | On | Off | 77.6 ± 4.0 | 78.9 ± 2.9 | 12.05 | 30/30 |
| 7 | On | On | 73.1 ± 5.8 | 145.1 ± 9.3 | 13.50 | 30/30 |
| 8 | Off | Off | 67.8 ± 8.7 | 68.6 ± 7.5 | 13.18 | 30/30 |
| 8 | Off | On | 65.6 ± 6.7 | 145.0 ± 7.9 | 14.34 | 30/30 |
| 8 | On | Off | 78.6 ± 3.7 | 79.2 ± 6.2 | 13.42 | 30/30 |
| 8 | On | On | 74.8 ± 0.9 | 146.0 ± 2.8 | 14.55 | 30/30 |
| 9 | Off | Off | 69.3 ± 2.3 | 70.2 ± 1.5 | 14.05 | 30/30 |
| 9 | Off | On | 67.2 ± 2.3 | 144.9 ± 3.2 | 15.43 | 30/30 |
| 9 | On | Off | 79.9 ± 2.8 | 81.0 ± 1.7 | 14.23 | 30/30 |
| 9 | On | On | 75.5 ± 1.5 | 147.7 ± 4.2 | 15.63 | 30/30 |
| 10 | Off | Off | 69.9 ± 1.8 | 70.4 ± 1.9 | 15.22 | 30/30 |
| 10 | Off | On | 66.3 ± 4.8 | 146.7 ± 3.9 | 16.50 | 30/30 |
| 10 | On | Off | 79.6 ± 3.1 | 80.2 ± 3.5 | 15.35 | 30/30 |
| 10 | On | On | 74.5 ± 2.0 | 145.8 ± 5.2 | 16.71 | 30/30 |

## M4 Max

| Cache (GiB) | 2-bit head | DFlash2 | General (tok/s) | Structured (tok/s) | Peak footprint (GB) | 300-token responses |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 4 | Off | Off | — | — | — | 27/30 |
| 4 | Off | On | — | — | — | 24/30 |
| 4 | On | Off | — | — | — | 27/30 |
| 4 | On | On | — | — | — | 24/30 |
| 5 | Off | Off | 109.1 ± 0.4 | 112.9 ± 0.3 | 9.90 | 30/30 |
| 5 | Off | On | — | — | — | 27/30 |
| 5 | On | Off | 120.7 ± 0.9 | 125.2 ± 0.6 | 9.98 | 30/30 |
| 5 | On | On | — | — | — | 27/30 |
| 6 | Off | Off | 109.4 ± 0.6 | 111.5 ± 0.4 | 10.87 | 30/30 |
| 6 | Off | On | 109.1 ± 0.3 | 276.2 ± 0.7 | 12.36 | 30/30 |
| 6 | On | Off | 120.8 ± 0.6 | 123.4 ± 0.2 | 11.08 | 30/30 |
| 6 | On | On | 118.8 ± 0.3 | 276.2 ± 0.5 | 12.58 | 30/30 |
| 7 | Off | Off | 111.5 ± 0.1 | 112.7 ± 0.2 | 11.99 | 30/30 |
| 7 | Off | On | 110.9 ± 0.5 | 274.5 ± 3.0 | 13.48 | 30/30 |
| 7 | On | Off | 123.5 ± 0.4 | 124.9 ± 0.6 | 12.18 | 30/30 |
| 7 | On | On | 121.0 ± 1.1 | 274.0 ± 1.9 | 13.67 | 30/30 |
| 8 | Off | Off | 112.9 ± 0.4 | 113.5 ± 0.2 | 13.04 | 30/30 |
| 8 | Off | On | 110.6 ± 0.5 | 272.8 ± 0.3 | 14.50 | 30/30 |
| 8 | On | Off | 125.2 ± 0.1 | 125.9 ± 0.2 | 13.15 | 30/30 |
| 8 | On | On | 121.2 ± 0.2 | 273.5 ± 2.3 | 14.74 | 30/30 |
| 9 | Off | Off | 113.6 ± 0.3 | 114.0 ± 0.4 | 14.30 | 30/30 |
| 9 | Off | On | 112.1 ± 0.6 | 273.2 ± 2.9 | 15.52 | 30/30 |
| 9 | On | Off | 125.8 ± 0.2 | 126.3 ± 0.6 | 14.36 | 30/30 |
| 9 | On | On | 122.6 ± 0.4 | 274.5 ± 3.9 | 15.83 | 30/30 |
| 10 | Off | Off | 113.8 ± 0.2 | 114.0 ± 0.2 | 15.30 | 30/30 |
| 10 | Off | On | 111.4 ± 0.3 | 275.4 ± 0.3 | 16.78 | 30/30 |
| 10 | On | Off | 126.4 ± 0.4 | 126.7 ± 0.5 | 15.61 | 30/30 |
| 10 | On | On | 122.4 ± 0.0 | 275.7 ± 0.9 | 16.98 | 30/30 |
