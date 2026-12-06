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
venv/bin/python generate.py --prompt "Write the Fibonacci sequence in Python"   # one answer
venv/bin/python generate.py --expert-cache-gb 6 --reasoning-effort low            # chat, smaller cache
```

In chat, `/reset` starts a new conversation and `/exit` (or an empty line) quits.

Each turn only processes the new message: the conversation's KV cache is kept.

### Python

```python
import sys; sys.path.insert(0, "/path/to/raon-turbo")
from engine import Engine

eng = Engine(expert_cache_gb=8)                        # downloads the model if needed
r = eng.chat([{"role": "user", "content": "Name three colors."}], max_tokens=256)
print(r["text"], r["decode_tok_s"], r["peak_gb"])
eng.close()
```

`chat()` and `complete()` (raw text) also take `temperature`, `top_p`, `stop`, `on_text` (streamed text) and
`reasoning_effort`.

### OpenAI-compatible server

```bash
venv/bin/python server.py --port 8080 --expert-cache-gb 8
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":200,"reasoning_effort":"low"}'
```

- Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`.
- Request fields: `stream`, `max_tokens`, `temperature`, `top_p`, `stop`, `reasoning_effort`,
  `chat_template_kwargs.enable_thinking`.
- One request at a time. A request that continues the previous conversation only processes the new messages.

### Options

| option | default | meaning |
|---|---|---|
| `--expert-cache-gb` | 8 | expert cache: 4, 5, 6, 7, 8, 9 or 10 GiB ([Expert cache guide](expert-cache.md)) |
| `--two-stage-head` | off | output head in two stages ([Faster decoding](#faster-decoding)) |
| `--draft` | off | speculative decoding with the DFlash2 draft ([Faster decoding](#faster-decoding)) |
| `--reasoning-effort` | model default (`high`) | `none`, `low`, `medium`, `high`, `xhigh`, `max` |
| `--thinking` | off | let the model think first |
| `--max-tokens`, `--temperature`, `--top-p` | 1024, 0, 1 | generation (temperature 0 = greedy) |
| `--prompt-mode` | pool | `scratch`: prompts through a buffer of all experts; faster prompts, about 0.9 GB more memory; same outputs |
| `--prefill-chunk` | 8192 | long prompts are processed in chunks of this many tokens (0 = all at once) |
| `--prompt-cache-gb` | 0.25 | with `--draft`: freed buffers MLX may keep while a prompt is processed (more = slightly faster long prompts, more memory) |
| `--cache-split` | plan | `even`: the same number of cache slots in every layer |
| `--model`, `--revision` | see `engine.py` | model location |
| `--prompt`, `--system` | | `generate.py`: one question and exit; a system message |
| `--host`, `--port` | 127.0.0.1, 8080 | `server.py` |
| `--experimental-batch` | off | `server.py` |
| `--decode-concurrency` | 8 | `server.py` (experimental batching only) |

The reasoning effort steers the model through a vector added in a few layers. It mostly changes how long the model
thinks, so it shows when thinking is on.

### Experimental batching

```sh
venv/bin/python server.py --expert-cache-gb 8 --experimental-batch --decode-concurrency 4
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
- `--draft`: the model's DFlash2 draft proposes several tokens and the model checks them in one pass. A checking pass
  uses the expert cache as it was at its start, so with the cache the output differs from plain decoding. Each request
  with `--draft` processes its whole prompt again. For the supported Raon-1 mini layout, draft verification batches
  the recurrent layers and uses the same disk-backed expert slots.
- Both help most on structured or repetitive answers (code, JSON, tables, lists).

## Files

| file | content |
|---|---|
| `generate.py`, `server.py` | command line chat and the OpenAI-compatible server |
| `engine.py` | model download, conversation KV cache, generation, the draft |
| `offload.py` | the per-layer expert cache and its plans, routing with the cache bonus, decoding, prompts |
| `store.py` | expert reads from the model's safetensors that bypass the OS file cache |
| `embedding.py` | the token embedding read from the model file on demand |
| `adapters/raon.py` | everything specific to Raon-1 mini, including the cache plans |
| `adapters/raon_pool.py` | prompt mode pool: the model's expert kernel choice for sub-batches (same bits) |
| `bench.py`, `bench_*.jsonl` | speed benchmark and its prompts |
| `docs/` | README figures and `make_figures.py` that draws them |
