# Using Raon Engine

[Back to the README](../README.md)

<details>
<summary>Download the model manually</summary>

Everything comes from [KRAFTON/Raon-1-mini-mlx](https://huggingface.co/KRAFTON/Raon-1-mini-mlx), tested at revision
`f4b4a36ab4e72fa29fdad69e08bd27309bf52fcf`:

- the model (NVFP4, `model-0000N-of-00004.safetensors`)
- the 2-bit first stage of the output head (`head_stage1_a2g64gm.safetensors`, for `--two-stage-head`)
- the DFlash2 draft in MLX format (`dflash2/`, for `--draft`)

```bash
venv/bin/hf download KRAFTON/Raon-1-mini-mlx --revision f4b4a36ab4e72fa29fdad69e08bd27309bf52fcf \
    --exclude "assets/*" --local-dir models/Raon-1-mini-mlx
venv/bin/python generate.py --model models/Raon-1-mini-mlx --two-stage-head --draft
```

</details>

### Command line

```bash
venv/bin/python generate.py --model KRAFTON/Raon-1-mini-mlx --prompt "Write the Fibonacci sequence in Python"   # one answer
venv/bin/python generate.py --model KRAFTON/Raon-1-mini-mlx --expert-cache-gb 6 --reasoning-effort low            # chat, smaller cache
```

In chat, `/reset` starts a new conversation and `/exit` (or an empty line) quits.

Each turn only processes the new message: the conversation's KV cache is kept.

### Python

```python
import sys

sys.path.insert(0, "/path/to/raon-engine")
from engine import Engine

eng = Engine(model="KRAFTON/Raon-1-mini-mlx", expert_cache_gb=8)  # downloads the model if needed
r = eng.chat([{"role": "user", "content": "Name three colors."}], max_tokens=256)
print(r["text"], r["decode_tok_s"], r["peak_gb"])
eng.close()
```

`chat()` and `complete()` (raw text) also take `temperature`, `top_p`, `top_k`, `stop`, `on_text` (streamed text) and
`reasoning_effort`; `chat()` also `enable_thinking`. The result also has `ttft_s` (time to the first token),
`decode_s` (first to last token), `reused_tokens` (prompt tokens taken from the conversation's KV cache) and, with a
Gemma 4 or Qwen4 MoE draft, `accepted_length` (tokens per verify call). `Engine(model=..., expert_cache_gb=...,
draft=True, resident_tables=..., cache_split=..., enable_thinking=...)` takes the command line options.

### OpenAI-compatible server

```bash
venv/bin/python server.py --model KRAFTON/Raon-1-mini-mlx --port 8080 --expert-cache-gb 8
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":200,"reasoning_effort":"low"}'
```

- Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`.
- Request fields: `stream`, `max_tokens`, `temperature`, `top_p`, `top_k`, `stop`, `reasoning_effort`,
  `chat_template_kwargs.enable_thinking`.
- One request at a time. A request that continues the previous conversation only processes the new messages;
  `usage.prompt_tokens_details.cached_tokens` says how many prompt tokens were reused. A non-streamed answer also
  carries the engine's numbers under `offload` (`ttft_s`, `decode_tok_s`, `peak_gb`, ...).

### Gemma 4 and Qwen4 MoE

`generate.py`, `server.py` and `bench.py` take `--model` and the same options for them:

```bash
G=mlx-community/gemma-4-26b-a4b-it-4bit; Q=mlx-community/Qwen4-35B-A3B-4bit-text
venv/bin/python generate.py --model $G                                    # fully in memory (about 15 GB)
venv/bin/python generate.py --model $G --expert-cache-gb 8 --draft        # experts on SSD, public draft
venv/bin/python generate.py --model $Q --expert-cache-gb 8 --thinking     # tables on disk too (about 11 GB)
venv/bin/python server.py --model $Q --expert-cache-gb 8 --resident-tables --draft --port 8080
venv/bin/python bench.py --model $Q --runs turbo:8,turbo:8:draft --repeat 3
```

| what | Gemma 4 26B-A4B | Qwen4 35B-A3B |
|---|---|---|
| fully in memory (no `--expert-cache-gb`) | about 15 GB | about 32 GB |
| `--expert-cache-gb` | 0.75 to 12.0 GiB (8 experts per layer to all) | 0.53 to 16.9 GiB |
| `--cache-split plan` (default) | plans for 4 and 8 GiB, other sizes even | plans for 4, 6, 8 and 10 GiB |
| `--resident-tables` | not needed (its embedding is the output head, in memory) | with `--expert-cache-gb`: tables in memory (11.0 GiB more), allows the decode pipeline |
| `--draft` | z-lab DFlash draft, 4 proposals checked per call; pauses below 3.0 tokens per call | RadixArk DFlash2 draft, 7 checked per call; pauses below 2.5 |
| `--thinking` / `chat_template_kwargs.enable_thinking` | the template's thinking switch; the thought channel (`<\|channel>thought ...`) is part of the answer text | the template's switch (system line "Reasoning effort is set to high", generation prompt ends with `<think>`); the thinking up to `</think>` is part of the answer text |
| `--reasoning-effort` | `none` only (thinking off) | `none` only |
| `--experimental-batch`, `--two-stage-head`, `--prompt-mode pool`, `--prompt-cache-gb`, `--sampled-draft-reentry`, `--relaxed-acceptance`, `--draft-packed-codebooks`, `--draft-request-consensus`, `--early-expert-reads`, `--metal-greedy-head`, `--partitioned-head` | Raon-1 mini only | Raon-1 mini only |
| `RAON_PLAIN_PIPELINE=0` | turns the decode pipeline off | turns it off (it is off anyway with the tables on disk) |

`--draft` applies to greedy requests (temperature 0); a sampled request decodes plainly with the same engine. A new
chat turn reuses the previous turn's KV cache with or without the draft. Like Raon-1 mini's draft it pauses where few
proposals pass (after 4 calls, 32 to 256 tokens decoded plainly, then it drafts again; `RAON_FALLBACK_BELOW` sets the
level, 0 = never). The draft pays off on code, math and repetitive answers; very short answers (Gemma 4 on KMMLU)
end before it can pause and stay slower ([speed on M4 Max](other-models.md#speed-on-m4-max)).
With `--expert-cache-gb` the draft lowers quality against the model in memory more than plain decoding does
([quality table](other-models.md#quality-against-the-model-in-memory)); with an 8 GiB
cache Qwen4 35B-A3B differs from the model in memory at about 1 token in 21 even without it.
Raw completions (`/v1/completions`, `complete()`) of the instruction-tuned Gemma 4 package give poor text (mlx_lm's
own generate does too); use chat.

### Benchmark

```bash
venv/bin/python bench.py --model KRAFTON/Raon-1-mini-mlx  # Raon-1 mini: turbo:8 turbo:4 resident
venv/bin/python bench.py --model mlx-community/gemma-4-26b-a4b-it-4bit \
    --runs resident,resident:draft,turbo:8,turbo:8:draft --repeat 3 \
    --prompts bench_prompts.jsonl,bench_structured.jsonl
```

For Gemma 4 and Qwen4 MoE a run is `resident[:flags]` or `turbo:GiB[:flags]` with the flags `draft`, `even`,
`tables` (Qwen4 MoE `--resident-tables`), `think` and `nopipe` (`RAON_PLAIN_PIPELINE=0`). Every prompt is a new
conversation with the model's chat template (the `user` field of the prompt files), greedy, up to `--max-new` tokens
(256); the expert cache stays warm across prompts. Then `--long-reps` generated prompts of each `--long` length
(2,048 and 8,192 tokens) measure prefill tok/s and the time to the first token. `--repeat` runs each setting again in
a fresh process (settings interleaved) and the summary gives means with 95% intervals over the clean repeats, peak
MLX memory per request and the process's peak footprint. A repeat is not clean when a heavy process (90% CPU or more,
Spotlight, bfs, Time Machine, another Python or inference engine) runs at its start or end, or the GPU is busy
(20% or more) between processes; such repeats are listed under `excluded repeats` with the reason in
`summary.json`, and decode tok/s including them is shown next to the clean value. Run an excluded repeat again with
`--first-repeat N --repeat 1 --runs SETTING --out OTHER` and join the folders with `--summarize FIRST,OTHER --out
JOINED` (a later folder's setting and repeat replaces the earlier one).

### Options

| option | default | meaning |
|---|---|---|
| `--expert-cache-gb` | 8 | expert cache: 4, 5, 6, 7, 8, 9 or 10 GiB ([Expert cache guide](expert-cache.md)); Gemma 4 26B-A4B and Qwen4 MoE: unset = fully in memory, a size (8 experts per layer up to all experts) = experts on SSD |
| `--two-stage-head` | off | output head in two stages ([Faster decoding](#faster-decoding)) |
| `--draft` | off | speculative decoding: Raon-1 mini with its DFlash2 draft; Gemma 4 26B-A4B and Qwen4 35B-A3B with a public draft, greedy requests only ([Faster decoding](#faster-decoding)) |
| `--sampled-draft-reentry` | off | resume DFlash2 sooner after partial acceptance during sampling. Requires `--draft` |
| `--relaxed-acceptance` | off | sampled requests with `--draft`: also accept a draft token the model gives probability ≥ TAU (e.g. 0.2). Outputs no longer follow the model's sampling distribution exactly; quality not yet measured. Requires `--draft` |
| `--draft-packed-codebooks` | unset | directory of lossless DFlash2 codebooks |
| `--reasoning-effort` | model default (`high`) | `none`, `low`, `medium`, `high`, `xhigh`, `max` (Gemma 4, Qwen4 MoE: `none` only) |
| `--thinking` | off | let the model think first (Gemma 4, Qwen4 MoE: their chat template's thinking switch) |
| `--max-tokens`, `--temperature`, `--top-p` | 1024, 0, 1 | generation (temperature 0 = greedy) |
| `--top-k` | 0 | limit sampling to the top 1–64 tokens (0 uses the full vocabulary) |
| `--prompt-mode` | pool | `scratch`: prompts through a buffer of all experts; faster prompts, about 0.9 GB more memory; same outputs (Gemma 4 and Qwen4 MoE: scratch only; their prompts also leave the experts of their last tokens in the cache) |
| `--prefill-chunk` | 8192 | long prompts are processed in chunks of this many tokens (0 = all at once) |
| `--prompt-cache-gb` | 0.25 | Raon-1 mini with `--draft`: freed buffers MLX may keep while a prompt is processed (more = slightly faster long prompts, more memory) |
| `--resident-tables` | off | Qwen4 MoE with `--expert-cache-gb`: keep the token embedding and the n-gram PLE tables in memory (11.0 GiB more) instead of reading their rows from the model files; same outputs |
| `--cache-split` | plan | `even`: the same number of cache slots in every layer (Gemma 4 26B-A4B has plans for 4 and 8 GiB, Qwen4 35B-A3B for 4, 6, 8 and 10 GiB; their other sizes are even) |
| `--model` (required), `--revision` | none, the tested revision | model location: a Hugging Face repo id or a local folder of Raon-1 mini, Gemma 4 or Qwen4 MoE; Raon-1 mini and the default Gemma 4 and Qwen4 repos are pinned, another repo defaults to its latest revision |
| `--prompt`, `--system` | | `generate.py`: one question and exit; a system message |
| `--host`, `--port` | 127.0.0.1, 8080 | `server.py` |
| `--experimental-batch` | off | `server.py` |
| `--decode-concurrency` | 8 | `server.py` (experimental batching only) |

The reasoning effort steers the model through a vector added in a few layers. It mostly changes how long the model
thinks, so it shows when thinking is on.

### Experimental batching

```sh
venv/bin/python server.py --model KRAFTON/Raon-1-mini-mlx --expert-cache-gb 8 --experimental-batch --decode-concurrency 4
```

The worker groups eligible requests that arrive within a 10 ms window, up to the configured cap
(default 8). They must use greedy decoding, the same tokenized prompt length, default reasoning effort
and no custom stop strings. Other requests use the single-request path. Batched decode requires the standard head and DFlash2 off.

Clients use the usual completion or chat endpoints and receive their own text, finish reason
and token counts. A batched response reports its actual `batch_size` in its server-side request metrics and
in the `offload` object of a non-streaming response. The set of rows stays fixed until every request in the batch ends. Batched calls start with fresh
conversation state and share the expert cache, so generation may differ from single-request results.
Prompts eligible for conversation prefix reuse run individually.

Set `--decode-concurrency 1` for sequential decoding. The server also accepts `--max-num-seqs` and
`--max-batch-size` as aliases for the same cap.

[Batch speed and quality by cache size](batching.md)

## Faster decoding

- `--two-stage-head`: a 2-bit copy of the output head, shipped with the model, picks the candidate tokens; the exact
  head scores only those. Same tokens as without it on the 32 benchmark prompts.
  The BF16 selector retries with 512 threads when the device rejects the 1,024-thread launch.
- `--draft`: the model's DFlash2 draft proposes several tokens and the model checks them in one pass. A checking pass
  uses the expert cache as it was at its start, so with the cache the output differs from plain decoding. Each request
  with `--draft` processes its whole prompt again. For the supported Raon-1 mini layout, draft verification batches
  the recurrent layers and uses the same disk-backed expert slots.
- With MLX 0.32.4 and Metal enabled, the disk-backed draft path overlaps the initial DFlash2 context projection with
  long-prompt processing. Metal kernels also batch expert projections during verification and combine routed
  and shared expert gates during single-token decoding.
- Sampled draft verification can use compact Metal kernels for `top_k` values from 1 to 64.
  For example, pass `--draft --two-stage-head --temperature 0.6 --top-k 20 --top-p 0.95`.
- Both help most on structured or repetitive answers (code, JSON, tables, lists).
- `--sampled-draft-reentry` shortens a sampled fallback chunk when recent DFlash2 proposals were accepted.
  This can change token sequences for a fixed seed. The expert cache stays warm across requests, so a changed
  sampled response can also affect the output of a later request. In the Python API, pass
  `sampled_draft_reentry=True` to `Engine` with `draft=True`.
- `--relaxed-acceptance TAU` (experimental) accepts more sampled draft tokens: a proposed token is kept when the usual test passes or when the model's probability for it is at least TAU. More tokens per check (about +0.29 at TAU 0.2 on recorded rounds), but the output distribution leans toward the draft's choices; on 32 sampled bench prompts the decode speed change was +4.5 tok/s [−10.3, +19.2] (95% CI), not separable from noise.
  Sampled checks then run in MLX instead of the compact Metal kernels above. In the Python API, pass
  `relaxed_acceptance=TAU` to `Engine` with `draft=True`.
- Gemma 4 and Qwen4 MoE with `--draft`: z-lab's DFlash draft (Gemma 4 26B-A4B) or RadixArk's DFlash2 draft (Qwen4
  35B-A3B) proposes tokens and the model checks 4 or 7 of them in one call; greedy requests only. Rejected rows leave
  the caches exactly, but a call of several rows rounds differently from one-row calls, so near-ties can break the
  other way ([Gemma 4 and Qwen4 MoE](other-models.md#speculative-decoding)).
- Gemma 4 and Qwen4 MoE: plain decoding submits the next token's step before reading the current token (same tokens
  and logits; off for Qwen4 MoE with its embedding tables on disk, on with `--resident-tables`). `RAON_PLAIN_PIPELINE=0`
  turns it off.
- Raon-1 mini, opt-in: `RAON_GPU_EMBEDDING=1` loads the token embedding (1.24 GiB, the same bytes as on disk) into GPU
  memory once. With it, `RAON_PLAIN_PIPELINE=1` lets plain decoding without `--draft` submit the next token's step
  before reading the current token (M4 Max, 8 GiB cache, 512 tokens: greedy +6.18 tok/s, 95% CI [+5.79, +6.50];
  temperature 0.6 +5.45 tok/s, [+5.27, +6.21]). With the same expert cache contents a request gives the same tokens as
  without it. A request that ends with an end-of-sequence token has already fed that token through the model, so the
  expert cache, and with it later requests and chat turns, can differ from a run without the option.

### Compressed DFlash2 codebooks

Build the files once from the local Raon-1 mini MLX checkpoint. The output directory must be empty.

```sh
venv/bin/python tools/pack_draft_codebooks.py models/Raon-1-mini-mlx models/raon-dflash2-codebooks
venv/bin/python generate.py --model models/Raon-1-mini-mlx --draft --draft-packed-codebooks models/raon-dflash2-codebooks
```

The same options work with `server.py`. The Metal lookup reconstructs the original BF16 values and saves about
68 MiB in the two resident codebook tables. The expert cache allocation is independent of this option.
With MLX 0.32.4 and disk-backed embeddings, greedy requests longer than the DFlash2 context window overlap
context projection with verification and cap MLX's reusable decode buffers at 384 MiB for that request.
Two additional options apply to the same long greedy requests with MLX 0.32.4, Metal, and disk-backed embeddings.
`--draft-request-consensus` uses packed codebooks and can reuse a seven-token continuation when at least two
occurrences in the current response agree. After a fully accepted eight-row verification, the lookup can match
a two-token suffix. The target model still verifies the proposal. `--early-expert-reads` starts SSD reads after
the GPU finishes using the current slots for a layer group. Both options are off by default and use the configured
expert cache capacity.
With packed codebooks and either option, eligible requests also cap reusable MLX prompt buffers at 62.5 MB.
The engine restores the configured prompt buffer limit when the request ends.

### Metal greedy output head

`--metal-greedy-head` is an optional native Metal path for the pinned Raon-1 mini MLX checkpoint.
It requires MLX 0.32.4, macOS 27 or later, an Xcode macOS 27 SDK, disk-backed embeddings, and
a GPU that can compile the Metal 4.1 tensor-operation shaders.
Build it with the Python environment that runs Raon Engine and a nanobind source checkout with its
`ext/robin_map` submodule initialized.

```sh
PYTHON="$VIRTUAL_ENV/bin/python" NANOBIND_SOURCE=/path/to/nanobind bash native/greedy_head/build.sh
python generate.py --model KRAFTON/Raon-1-mini-mlx --draft --metal-greedy-head --max-tokens 300
```

The same flag works in `server.py`. For greedy prompts longer than the DFlash2 window, the kernel checks
six to eight rows together using the existing output weights. It returns token IDs when the score
separation is sufficient under its rounding bound and uses the existing output projection otherwise.
Sampling uses the regular path. The expert cache uses the configured capacity.

### Partitioned MXFP8 output head

`--partitioned-head FILE` supports the same checkpoint and hardware as
`--metal-greedy-head` and also requires `--draft`. The commands below build the
native extension and create the packed file from the local checkpoint.

```sh
PYTHON="$VIRTUAL_ENV/bin/python" NANOBIND_SOURCE=/path/to/nanobind bash native/partitioned_head/build.sh
python tools/pack_partitioned_head.py /path/to/Raon-1-mini-mlx /path/to/output-head.safetensors
python generate.py --model KRAFTON/Raon-1-mini-mlx --draft --partitioned-head /path/to/output-head.safetensors --max-tokens 300
```

The flag also works in `server.py` and is mutually exclusive with `--metal-greedy-head`.
The packed file takes about 655 MiB on disk. In memory it replaces the original
output weights and adds about 1 MiB of lookup data. For long greedy requests,
the GPU uses partial scores and a bound on the remaining score to skip the second projection for some tiles.
If it cannot decide, the engine computes the full scores in the original
accumulation order. On 10–24 verification rows, the engine scores directly
from the packed layout. The 16- and 24-row kernels also reuse each input
vector across several vocabulary scores. Sampling outside verification can
use the existing two-stage candidate selection if enabled. Disk embeddings
and the expert cache capacity are configured as before.

## Files

| file | content |
|---|---|
| `generate.py`, `server.py` | command line chat and the OpenAI-compatible server |
| `engine.py` | model download, conversation KV cache, generation, the draft |
| `specdec.py` | the public DFlash / DFlash2 drafts of Gemma 4 and Qwen4 MoE and taking rejected rows back out |
| `offload.py` | the per-layer expert cache and its plans, routing with the cache bonus, decoding, prompts |
| `store.py` | expert reads from the model's safetensors that bypass the OS file cache |
| `embedding.py` | embedding tables read from the model file on demand (Raon-1 mini's token embedding; Qwen4 MoE's token embedding and n-gram PLE tables) |
| `adapters/__init__.py` | picks the adapter of a model from its `config.json` `model_type` |
| `adapters/raon.py` | everything specific to Raon-1 mini, including the cache plans |
| `adapters/resident.py`, `adapters/gemma4.py`, `adapters/qwen4.py` | Gemma 4 and Qwen4 MoE with their MLX model code: fully in memory, or their MoE calls patched for the expert offload; their cache plans |
| `adapters/affine_moe.py` | expert offload pieces shared by MoE models with affine-quantized experts (nine-piece records, slots) |
| `vendor/mlx_lm_qwen4/` | the Qwen4 MoE model code of mlx-lm, not yet in a release ([vendor/README.md](../vendor/README.md)) |
| `tools/tiny_qwen4.py` | a tiny random Qwen4 package for tests |
| `adapters/raon_pool.py` | prompt mode pool: the model's expert kernel choice for sub-batches (same bits) |
| `bench.py`, `bench_*.jsonl` | speed benchmark and its prompts |
| `docs/` | README figures and `make_figures.py` that draws them |
