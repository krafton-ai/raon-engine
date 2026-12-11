"""OpenAI-compatible HTTP server for Raon-1 mini, Gemma 4 or Qwen4 MoE (one request at a time); the engine options are
generate.py's (expert cache, draft, ...).

  python server.py --model KRAFTON/Raon-1-mini-mlx --expert-cache-gb 8 --port 8080
  python server.py --model mlx-community/Qwen4-35B-A3B-4bit-text --expert-cache-gb 8 --draft
  curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \\
       -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":200}'

Endpoints (OpenAI API, as llama.cpp server / mlx_lm.server / vLLM): GET /v1/models, GET /health,
POST /v1/chat/completions and POST /v1/completions (stream true/false; max_tokens, temperature, top_p, top_k, stop).
Clients send the whole conversation each time; when it continues the previous one (same earlier messages and the
previous answer unchanged), only the new messages are prefilled (like llama.cpp's prompt cache; usage
prompt_tokens_details.cached_tokens counts the reused tokens). Requests are served
one after another (batch 1) by one worker thread that owns the model (MLX GPU streams belong to the thread that
created them); HTTP threads hand requests to it and relay its output. One conversation is cached at a time.
Use --experimental-batch to opt into request batching."""
import argparse, json, os, queue, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

def _raon_model(name):
    """Whether --model is Raon-1 mini, read from its config.json without importing MLX; a model whose
    config is not on this Mac yet counts as Raon-1 mini only by its name."""
    if name is None:
        return True
    try:
        if Path(name).is_dir():
            config = Path(name) / "config.json"
        else:
            from huggingface_hub import try_to_load_from_cache
            config = try_to_load_from_cache(name, "config.json")
            config = Path(config) if isinstance(config, str) else None
        if config is not None and config.is_file():
            return json.loads(config.read_text()).get("model_type") == "raon1_mini"
    except (OSError, ValueError):
        pass
    return "raon" in name.lower()


def _tune_metal_submission():
    """Set Raon-1 mini's draft submission thresholds before MLX snapshots its environment (tuned for its DFlash2
    generator on M4 Max, used on every Apple silicon Mac; Gemma 4 and Qwen4 MoE keep MLX's defaults, as in
    generate.py)."""
    ops, memory = "MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER"
    if sys.platform != "darwin" or ops in os.environ or memory in os.environ:
        return
    try:
        chip = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, check=False,
        )
    except OSError:
        return
    if chip.returncode == 0 and chip.stdout.strip().startswith("Apple M"):
        os.environ[ops] = "12"
        os.environ[memory] = "12"


if __name__ == "__main__":
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument("--draft", action="store_true")
    bootstrap.add_argument("--model", default=None)
    known = bootstrap.parse_known_args()[0]
    if known.draft and _raon_model(known.model):
        _tune_metal_submission()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import effort_error, validate_seed, validate_top_k
from generate import add_engine_args, engine_from, positive_int

MODEL_ID = "raon-1-mini"  # replaced by the loaded model's id
EFFORTS = ()  # the loaded model's reasoning efforts


class Cancelled(Exception):
    pass


class Worker(threading.Thread):
    """Loads the engine and runs requests in order. submit() returns a queue that receives ("text", piece) items,
    then ("done", result) or ("error", exception)."""

    def __init__(self, args):
        super().__init__(daemon=True)
        self.args, self.jobs, self.ready = args, queue.Queue(), threading.Event()
        self.load_error = None

    def run(self):
        try:
            self.eng = engine_from(self.args)
            if self.args.experimental_batch and self.args.decode_concurrency > 1 and not self.eng.ad.OFFLOAD:
                raise ValueError(f"--experimental-batch: Raon-1 mini only, not {self.eng.ad.NAME}")
        except BaseException as e:  # report and stop
            self.load_error = e
            return
        finally:
            self.ready.set()
        batching = self.args.experimental_batch and self.args.decode_concurrency > 1
        pending = None
        while True:
            job = self.jobs.get() if pending is None else pending
            pending = None
            if job[4].is_set():
                continue
            if batching and (prompt := self._batch_prompt(job)) is not None:
                jobs, prompts = [job], [prompt]
                deadline = time.monotonic() + 0.01
                while len(jobs) < self.args.decode_concurrency:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        candidate = self.jobs.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if candidate[4].is_set():
                        continue
                    row = self._batch_prompt(candidate)
                    if row is None or len(row) != len(prompt):
                        pending = candidate
                        break
                    jobs.append(candidate)
                    prompts.append(row)
                live = [(j, p) for j, p in zip(jobs, prompts) if not j[4].is_set()]
                if len(live) > 1:
                    self._run_batch(*zip(*live))
                elif live:
                    self._run_single(live[0][0])
                continue
            self._run_single(job)

    def _batch_prompt(self, job):
        is_chat, inp, gen, _, cancel = job
        if (cancel.is_set() or not gen["temperature"] <= 0 or any(gen["stop"])
                or gen.get("reasoning_effort") is not None or self.eng.effort != self.eng.default_effort):
            return None
        try:
            text = self.eng.render(inp, gen.get("enable_thinking")) if is_chat else inp
            if not text or (self.eng.cache_text and text.startswith(self.eng.cache_text)):
                return None  # keep prefix reuse on the existing single-request path
            ids = self.eng.encode(text)
            return ids if len(ids) >= 3 else None
        except Exception:
            return None  # the ordinary path reports the error to its own client

    def _run_single(self, job):
        is_chat, inp, gen, out, cancel = job
        if cancel.is_set():
            return

        def on_text(s):
            if cancel.is_set():
                raise Cancelled()
            out.put(("text", s))

        try:
            fn = self.eng.chat if is_chat else self.eng.complete
            out.put(("done", fn(inp, on_text=on_text, **gen)))
        except Exception as e:
            out.put(("error", e))

    def _run_batch(self, jobs, prompts):
        limits = [job[2]["max_tokens"] for job in jobs]
        completed = set()

        def cancelled(row):
            return jobs[row][4].is_set()

        def on_text(row, piece):
            if not cancelled(row):
                jobs[row][3].put(("text", piece))

        def on_done(row, result):
            completed.add(row)
            if not cancelled(row):
                jobs[row][3].put(("done", result))

        try:
            self.eng.run_batch(prompts, limits, cancelled, on_text, on_done)
        except Exception as e:
            for row, job in enumerate(jobs):
                if row not in completed and not cancelled(row):
                    job[3].put(("error", e))

    def submit(self, is_chat, inp, gen):
        out, cancel = queue.Queue(), threading.Event()
        self.jobs.put((is_chat, inp, gen, out, cancel))
        return out, cancel


def make_handler(worker, default_max_tokens):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[http] {self.address_string()} {fmt % args}", file=sys.stderr)

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model",
                                                                     "owned_by": "local"}]})
            if self.path.rstrip("/") == "/health":
                if not worker.is_alive():
                    return self._json(503, {"status": "error", "message": "the model worker stopped"})
                return self._json(200, {"status": "ok"})
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            path = self.path.rstrip("/")
            if path not in ("/v1/chat/completions", "/v1/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            is_chat = path == "/v1/chat/completions"
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the body must be a JSON object")
                if is_chat:
                    inp = req.get("messages")
                    if not (isinstance(inp, list) and inp):
                        raise ValueError("messages must be a non-empty list")
                    for m in inp:
                        if not (isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")
                                and isinstance(m.get("content"), str)):
                            raise ValueError("each message needs a role (system, user or assistant) and a text "
                                             "content")
                else:
                    inp = req.get("prompt")
                    if isinstance(inp, list):
                        if not (len(inp) == 1 and isinstance(inp[0], str)):
                            raise ValueError("only one text prompt is supported")
                        inp = inp[0]
                    if not (isinstance(inp, str) and inp):
                        raise ValueError("prompt must be a non-empty string")
                stop = req.get("stop") or []
                stop = [stop] if isinstance(stop, str) else list(stop)
                if not all(isinstance(x, str) for x in stop):
                    raise ValueError("stop must be a string or a list of strings")
                given = [req[k] for k in ("max_tokens", "max_completion_tokens") if req.get(k) is not None]
                max_tokens = given[0] if given else default_max_tokens  # an explicit 0 is an error, not the default
                if not (type(max_tokens) is int and max_tokens >= 1):
                    raise ValueError("max_tokens must be an integer >= 1")
                top_k = req.get("top_k", 0)
                validate_top_k(top_k)
                seed = req.get("seed")
                validate_seed(seed)
                gen = dict(max_tokens=max_tokens, temperature=float(req.get("temperature") or 0.0),
                           top_p=float(req.get("top_p") or 1.0), top_k=top_k, seed=seed, stop=stop)
                effort = req.get("reasoning_effort") or (req.get("chat_template_kwargs") or {}).get("reasoning_effort")
                if effort is not None:
                    if effort not in EFFORTS:
                        raise ValueError(effort_error(effort, EFFORTS))
                    gen["reasoning_effort"] = effort
                thinking = (req.get("chat_template_kwargs") or {}).get("enable_thinking")
                if thinking is not None:
                    if not isinstance(thinking, bool):
                        raise ValueError("chat_template_kwargs.enable_thinking must be true or false")
                    if is_chat:
                        gen["enable_thinking"] = thinking
            except Exception as e:
                return self._json(400, {"error": {"message": f"bad request: {e}"}})
            rid = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            usage = lambda r: {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                               "total_tokens": r["prompt_tokens"] + r["completion_tokens"],
                               "prompt_tokens_details": {"cached_tokens": r["reused_tokens"]}}
            out, cancel = worker.submit(is_chat, inp, gen)
            stream = bool(req.get("stream"))
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
            obj_type = "chat.completion.chunk" if is_chat else "text_completion"

            def send(piece=None, finish=None, extra=None, first=False):
                if is_chat:
                    delta = {"role": "assistant", "content": ""} if first else ({"content": piece} if piece else {})
                    choice = {"index": 0, "delta": delta, "finish_reason": finish}
                else:
                    choice = {"index": 0, "text": piece or "", "logprobs": None, "finish_reason": finish}
                obj = {"id": rid, "object": obj_type, "created": created, "model": MODEL_ID, "choices": [choice]}
                if extra:
                    obj.update(extra)
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()

            try:
                if stream and is_chat:
                    send(first=True)
                while True:
                    try:
                        kind, val = out.get(timeout=5)
                    except queue.Empty:
                        if worker.is_alive():
                            continue
                        kind, val = "error", RuntimeError("the model worker stopped")
                    if kind == "text":
                        if stream:
                            send(val)
                    elif kind == "error":
                        msg = f"{type(val).__name__}: {val}"
                        if stream:
                            self.wfile.write(b"data: " + json.dumps({"error": {"message": msg}}).encode() + b"\n\n")
                            return
                        return self._json(500, {"error": {"message": msg}})
                    else:
                        r = val
                        break
                print(f"[req] {json.dumps({k: v for k, v in r.items() if k != 'text'})}", file=sys.stderr)
                if stream:
                    send(finish=r["finish_reason"], extra={"usage": usage(r)})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                choice = ({"index": 0, "message": {"role": "assistant", "content": r["text"]},
                           "finish_reason": r["finish_reason"]} if is_chat else
                          {"index": 0, "text": r["text"], "logprobs": None, "finish_reason": r["finish_reason"]})
                self._json(200, {"id": rid, "object": "chat.completion" if is_chat else "text_completion",
                                 "created": created, "model": MODEL_ID, "choices": [choice], "usage": usage(r),
                                 "offload": {k: v for k, v in r.items() if k not in ("text", "finish_reason")}})
            except (BrokenPipeError, ConnectionResetError):
                cancel.set()  # the worker stops at the next token and resets the conversation cache
                print("[req] client disconnected", file=sys.stderr)

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    add_engine_args(ap)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-tokens", type=positive_int, default=1024, help="default when a request gives none")
    ap.add_argument("--experimental-batch", action="store_true",
                    help="group compatible greedy requests (experimental)")
    ap.add_argument("--decode-concurrency", "--max-num-seqs", "--max-batch-size",
                    type=int, choices=range(1, 9), default=8,
                    help="maximum requests per experimental decode batch (default: 8; 1 runs sequentially)")
    a = ap.parse_args()
    if a.experimental_batch and a.decode_concurrency > 1 and (a.draft or a.two_stage_head):
        ap.error("--experimental-batch requires the standard head and no --draft")
    worker = Worker(a)
    worker.start()
    worker.ready.wait()
    if worker.load_error:
        sys.exit(f"load failed: {worker.load_error}")
    global MODEL_ID, EFFORTS
    MODEL_ID, EFFORTS = worker.eng.model_id, worker.eng.ad.EFFORTS
    try:
        srv = ThreadingHTTPServer((a.host, a.port), make_handler(worker, a.max_tokens))
    except OSError as e:
        sys.exit(f"cannot listen on {a.host}:{a.port}: {e.strerror}")
    print(f"[server] http://{a.host}:{a.port}/v1/chat/completions (model id {MODEL_ID})", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
