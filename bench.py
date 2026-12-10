"""Speed benchmark: 32 prompts (8 domains x 4, tokenized with the chat template) in one process per setting.

  python bench.py                                  # default runs: turbo:8 turbo:4 resident
  python bench.py --runs turbo:8,turbo:6 --out results-mymac
  run = turbo:GiB[:flag...] or resident[:flag...]; flags: head, draft, scratch (prompt mode), even (cache split)

Each run is a fresh process: the model files are dropped from the OS cache first (so disk reads hit the SSD), the
expert cache starts empty and stays warm across the 32 prompts (like one chat session), greedy decoding, thinking
off, up to 256 new tokens per prompt. `resident` = the original model fully in memory (needs ~18.4 GB; on a 24 GB
Mac it may fail or swap, which is recorded). Also measured once: random 4.7 MB expert reads from the SSD (1-16
threads) and the machine (chip, memory, macOS). Close other apps while measuring.
Then two 8K-token prompts are prefilled (time and peak memory; pieces of --prefill-chunk tokens).
Writes OUT/results.jsonl (per prompt), OUT/summary.json and OUT/summary.md."""
from contextlib import nullcontext
import argparse, ctypes, fcntl, json, os, platform, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PAGE = 16384


def residency(path, evict=False):
    """Fraction of the file in the OS page cache; evict=True drops it first (msync MS_INVALIDATE)."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    addr = libc.mmap(None, size, 1, 1, fd, 0)
    if evict:
        assert libc.msync(ctypes.c_void_p(addr), size, 2) == 0, ctypes.get_errno()
    n = (size + PAGE - 1) // PAGE
    vec = ctypes.create_string_buffer(n)
    libc.mincore(ctypes.c_void_p(addr), size, vec)
    libc.munmap(ctypes.c_void_p(addr), size)
    os.close(fd)
    return sum(1 for b in vec.raw if b & 1) / n


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        return f"error: {e}"


def machine():
    hw = sh(["system_profiler", "SPHardwareDataType"])
    pick = lambda k: next((l.split(":", 1)[1].strip() for l in hw.splitlines() if l.strip().startswith(k)), None)
    return dict(model_name=pick("Model Name"), model_id=pick("Model Identifier"), chip=pick("Chip"),
                cores=pick("Total Number of Cores"), memory=pick("Memory"),
                macos=sh(["sw_vers", "-productVersion"]), build=sh(["sw_vers", "-buildVersion"]),
                python=platform.python_version())


def top_procs():
    return sh(["ps", "-Ao", "pid,pcpu,rss,comm", "-r"]).splitlines()[:8]


def ssd(path, n=300, rec=4_700_160):
    """Random reads of one expert's size (16 KiB aligned) from a model file, 1-16 threads, cold OS cache."""
    nrec = os.path.getsize(path) // rec - 1
    fd = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
    out = []
    for th in (1, 4, 8, 16):
        residency(path, evict=True)
        ids = random.Random(th).sample(range(nrec), n)
        bufs = [bytearray(rec) for _ in range(th)]
        t = time.perf_counter()
        with ThreadPoolExecutor(th) as ex:
            tot = sum(ex.map(lambda i: os.preadv(fd, [bufs[i % th]], ids[i] * rec), range(n)))
        dt = time.perf_counter() - t
        out.append(dict(threads=th, GBps=round(tot / dt / 1e9, 2), ms_per_expert=round(1e3 * dt / n, 3)))
        print(f"[ssd] {th:2d} threads: {out[-1]['GBps']} GB/s, {out[-1]['ms_per_expert']} ms per expert", flush=True)
    os.close(fd)
    return out


def one(a):
    """One run in this process; prints one JSON line per prompt and a final summary line."""
    import mlx.core as mx
    from mlx_lm import load
    from embedding import use_disk_embedding
    from adapters import model as adapter
    from engine import prefill
    from offload import Offload
    mode, *flags = a.one.split(":")
    if mode not in ("turbo", "resident"):
        raise SystemExit(f"unknown run {a.one!r}: turbo:GiB[:flags] or resident[:flags]")
    gb = int(flags.pop(0)) if mode != "resident" else 0
    head, draft = "head" in flags, "draft" in flags
    prompt_mode = "scratch" if "scratch" in flags else "pool"
    cache_split = "even" if "even" in flags else "plan"
    mx.set_cache_limit(256 * 2**20)
    t0 = time.perf_counter()
    if mode == "resident":
        model, tok = load(a.pkg, trust_remote_code=True)
        off = None
    else:
        model, tok = load(a.pkg, trust_remote_code=True, lazy=True)
        disk_embedding = use_disk_embedding(model, a.pkg)
        off = Offload(model, a.pkg, gb, prompt_mode=prompt_mode, cache_split=cache_split, ad=adapter,
                      plain_decode=not draft and disk_embedding)
    load_s = time.perf_counter() - t0
    adapter.eval_cache_per_layer(model)
    G = type(model).__init__.__globals__
    if head:
        adapter.enable_two_stage_head(G, model, a.pkg)
    gen, rounds = None, [0]
    if draft:
        gen = adapter.draft_generator(G, model, a.pkg, offload=off is not None, prompt_cache_gb=a.prompt_cache_gb, offloader=off)
        rounds = adapter.draft_verify_counter(gen)  # verification passes: tokens / passes = accepted length
    eos = set(tok.eos_token_ids)
    greedy = adapter.sampling(G)
    mx.reset_peak_memory()
    for line in open(a.prompts):
        it = json.loads(line)
        ids = it["input_ids"]
        if off:
            off.reset_stats()
        rounds[0] = 0
        toks = []
        t = time.perf_counter()
        if gen is not None:  # the generator processes the prompt itself: decode time starts at the first token
            t_first = None
            for y in gen.stream(ids, it["max_new"], eos=eos, sampling=greedy):
                if t_first is None:
                    t_first = time.perf_counter()
                toks.append(int(y))
            t_end = time.perf_counter()
            t_pre, dt, n_dec = t_first - t, t_end - t_first, len(toks) - 1
        else:
            cache = model.make_cache()
            prefill(model, ids[:-1], cache, a.prefill_chunk)
            t1 = time.perf_counter()
            y = ids[-1]
            with (adapter.head_request(G, model, greedy) if head else nullcontext()):
                for _ in range(it["max_new"]):
                    lg = model(mx.array([[y]]), cache=cache)[0, -1]
                    y = adapter.greedy(G, lg)
                    if off and off.plain_decode:
                        off.complete_plain_token()
                    toks.append(y)
                    if y in eos:
                        break
            t_end = time.perf_counter()
            t_pre, dt, n_dec = t1 - t, t_end - t1, len(toks)
        if off:
            off.finish()
        st = off.stats() if off else {}
        rec = dict(run=a.one, id=it["id"], domain=it.get("domain"), n_prompt=len(ids), n_new=len(toks), n_decode=n_dec,
                   decode_s=dt, prefill_s=t_pre, hits=st.get("hits"), access=st.get("access"),
                   disk_reads=st.get("n_read"), skipped=st.get("dropped"), peak_gb=mx.get_peak_memory() / 1e9,
                   draft_rounds=rounds[0] if gen is not None else None, tokens=toks,
                   matches_reference=toks == it.get("ref_tokens", [])[: len(toks)] if "ref_tokens" in it else None)
        print("REC " + json.dumps(rec), flush=True)
    print("LOAD " + json.dumps(dict(run=a.one, load_s=load_s)), flush=True)
    if a.no_long:
        return
    for line in open(HERE / "bench_long.jsonl"):  # 8K-token prompt prefill (time, peak memory)
        it = json.loads(line)
        cache = model.make_cache()
        mx.reset_peak_memory()
        t = time.perf_counter()
        prefill(model, it["input_ids"], cache, a.prefill_chunk)
        print("LONG " + json.dumps(dict(run=a.one, id=it["id"], tokens=len(it["input_ids"]), chunk=a.prefill_chunk,
                                        prefill_s=time.perf_counter() - t, peak_gb=mx.get_peak_memory() / 1e9)),
              flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--runs", default="turbo:8,turbo:4,resident",
                    help="comma list of turbo:CACHE_GB[:head][:draft][:scratch][:even] (head = two-stage output head, draft = "
                         "DFlash2 speculative decoding, scratch = prompt mode scratch, even = even cache split) or resident[:head][:draft]")
    ap.add_argument("--prompts", default=str(HERE / "bench_prompts.jsonl"),
                    help="prompt file (JSON lines: id, input_ids with the chat template applied, max_new)")
    ap.add_argument("--model", default=None, help="Hugging Face repo id or local folder (default: as generate.py)")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--no-ssd", action="store_true")
    ap.add_argument("--no-long", action="store_true", help="skip the 8K-token prefill test")
    ap.add_argument("--prefill-chunk", type=int, default=None, help="prompt tokens per prefill piece (default: generate.py's)")
    ap.add_argument("--prompt-cache-gb", type=float, default=None, help="with draft: as generate.py's (default: its default)")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--pkg", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.prefill_chunk is None:
        from engine import PREFILL_CHUNK
        a.prefill_chunk = PREFILL_CHUNK
    if a.prompt_cache_gb is None:
        from engine import PROMPT_CACHE_GB
        a.prompt_cache_gb = PROMPT_CACHE_GB
    if a.one:
        return one(a)
    import engine
    model = a.model or engine.REPO
    pkg = engine.model_dir(model, engine.REVISION if model.lower() == engine.REPO.lower() else None)
    expert_files = sorted(str(p) for p in Path(pkg).glob("model-*.safetensors"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = dict(machine=machine(), started=time.strftime("%Y-%m-%d %H:%M:%S %z"), runs=a.runs.split(","))
    print(json.dumps(info["machine"], ensure_ascii=False), flush=True)
    info["ssd"] = None if a.no_ssd else ssd(os.path.realpath(expert_files[0]))
    summary = []
    n_prompts = sum(1 for line in open(a.prompts) if line.strip())
    with open(out / "results.jsonl", "a") as fr:
        for run in a.runs.split(","):
            procs0 = top_procs()
            if run != "resident":
                for f in expert_files:  # cold OS file cache for the expert reads
                    residency(os.path.realpath(f), evict=True)
            print(f"[run] {run} {time.strftime('%H:%M:%S')}", flush=True)
            p = subprocess.run([sys.executable, __file__, "--one", run, "--pkg", pkg] + [
                                "--prefill-chunk", str(a.prefill_chunk), "--prompt-cache-gb", str(a.prompt_cache_gb),
                                "--prompts", a.prompts] +
                               (["--no-long"] if a.no_long else []),
                               capture_output=True, text=True)
            recs = [json.loads(l[4:]) for l in p.stdout.splitlines() if l.startswith("REC ")]
            load = [json.loads(l[5:]) for l in p.stdout.splitlines() if l.startswith("LOAD ")]
            long = [json.loads(l[5:]) for l in p.stdout.splitlines() if l.startswith("LONG ")]
            for r in long:
                fr.write(json.dumps(dict(r, kind="long_prefill")) + "\n")
            for r in recs:
                fr.write(json.dumps(r) + "\n")
            n, d = sum(r["n_new"] for r in recs), sum(r["decode_s"] for r in recs)
            nd, tp = sum(r["n_decode"] for r in recs), sum(r["prefill_s"] + r["decode_s"] for r in recs)
            rounds = sum(r["draft_rounds"] or 0 for r in recs)
            s = dict(run=run, ok=len(recs) == n_prompts, exit_code=p.returncode, prompts=len(recs), tokens=n,
                     tok_s=round(nd / d, 1) if d else None, ms_per_token=round(1e3 * d / nd, 2) if nd else None,
                     tok_s_with_prompt=round(n / tp, 1) if tp else None,
                     accepted_per_round=round(n / rounds, 2) if rounds else None,
                     peak_gb=round(max((r["peak_gb"] for r in recs), default=0), 2),
                     load_s=round(load[0]["load_s"], 1) if load else None,
                     prefill_s_mean=round(sum(r["prefill_s"] for r in recs) / max(len(recs), 1), 2),
                     long_prefill_s=round(sum(r["prefill_s"] for r in long) / len(long), 2) if long else None,
                     long_peak_gb=round(max(r["peak_gb"] for r in long), 2) if long else None,
                     procs_start=procs0, procs_end=top_procs())
            if recs and recs[0]["access"]:
                acc = sum(r["access"] for r in recs)
                s.update(hit_rate=round(sum(r["hits"] for r in recs) / acc, 3),
                         disk_reads_per_token=round(sum(r["disk_reads"] for r in recs) / n, 1),
                         skipped_per_token=round(sum(r["skipped"] for r in recs) / n, 1))
            if p.returncode != 0:
                s["error"] = (p.stderr or "")[-2000:]
            summary.append(s)
            print(f"[run] {run}: {s.get('tok_s')} tok/s, peak {s['peak_gb']} GB, ok={s['ok']}", flush=True)
    info["ended"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    info["summary"] = summary
    (out / "summary.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    mc = info["machine"]
    lines = [f"# Raon-1 mini offload speed — {mc['model_name']} ({mc['chip']}, {mc['memory']}, macOS {mc['macos']})", "",
             f"Measured {info['started']} to {info['ended']}, {n_prompts} prompts ({Path(a.prompts).name}), greedy. Decode tok/s excludes the prompt.", "",
             "| run | decode tok/s | tok/s with prompt | accepted/round | ms/token | peak memory GB | short prefill s | 8K prefill s | 8K peak memory GB | hit rate | disk reads/token | dropped experts/token | ok |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for s in summary:
        lines.append(f"| {s['run']} | {s.get('tok_s')} | {s.get('tok_s_with_prompt')} | {s.get('accepted_per_round') or '—'} | "
                     f"{s.get('ms_per_token')} | {s['peak_gb']} | {s['prefill_s_mean']} | "
                     f"{s.get('long_prefill_s')} | {s.get('long_peak_gb')} | {s.get('hit_rate', '—')} | "
                     f"{s.get('disk_reads_per_token', '—')} | {s.get('skipped_per_token', '—')} | {'yes' if s['ok'] else 'FAILED'} |")
    if info["ssd"]:
        lines += ["", "SSD random 4.7 MB reads: " + ", ".join(f"{x['threads']} threads {x['GBps']} GB/s" for x in info["ssd"])]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
