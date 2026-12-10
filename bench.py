"""Speed benchmark: 32 prompts (8 domains x 4, tokenized with the chat template) in one process per setting.

  python bench.py --model KRAFTON/Raon-1-mini-mlx   # default runs: turbo:8 turbo:4 resident
  python bench.py --model KRAFTON/Raon-1-mini-mlx --runs turbo:8,turbo:6 --out results-mymac
  run = turbo:GiB[:flag...] or resident[:flag...]; flags: head, draft, scratch (prompt mode), even (cache split)
  python bench.py --model mlx-community/gemma-4-26b-a4b-it-4bit --runs resident,turbo:8,turbo:8:draft --repeat 3

Gemma 4 and Qwen4 MoE (--model) run through the engine as generate.py and server.py do: each prompt is a new
conversation with the model's own chat template, greedy, up to --max-new tokens (default 256). Their flags: draft
(the public draft), even (cache split), tables (Qwen4 MoE: --resident-tables), think (thinking on), nopipe
(RAON_PLAIN_PIPELINE=0); `resident` = fully in memory. Their long prompts are generated records of --long tokens
(default 2048 and 8192, --long-reps different ones each), with prefill time, time to first token and peak memory.
--repeat runs every setting that many times (fresh processes, settings interleaved) for 95% intervals. A repeat with
a heavy process (Spotlight, bfs, another Python, >= 90% CPU) or another GPU user at its start or end is left out of
the speed numbers; run it again with --first-repeat into another folder and join them with --summarize.

Each run is a fresh process: the model files are dropped from the OS cache first (so disk reads hit the SSD), the
expert cache starts empty and stays warm across the 32 prompts (like one chat session), greedy decoding, thinking
off, up to 256 new tokens per prompt. `resident` = the original model fully in memory (needs ~18.4 GB; on a 24 GB
Mac it may fail or swap, which is recorded). Also measured once: random 4.7 MB expert reads from the SSD (1-16
threads) and the machine (chip, memory, macOS). Close other apps while measuring.
Then two 8K-token prompts are prefilled (time and peak memory; pieces of --prefill-chunk tokens).
Writes OUT/results.jsonl (per prompt), OUT/summary.json and OUT/summary.md."""
from contextlib import nullcontext
import argparse, ctypes, fcntl, json, os, platform, random, re, subprocess, sys, time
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


def busy_procs(limit=20.0):
    """Other processes using at least `limit` % CPU (ps's recent average), e.g. Spotlight (mds_stores), bfs, another
    benchmark: a speed run with any of them is suspect."""
    own = {os.getpid()}
    out = []
    for line in sh(["ps", "-Ao", "pid,ppid,pcpu,comm"]).splitlines()[1:]:
        f = line.split(None, 3)
        if len(f) == 4 and f[0].isdigit() and int(f[0]) not in own and int(f[1]) not in own:
            try:
                if float(f[2]) >= limit and Path(f[3]).name not in ("ps",):
                    out.append(f"{f[0]} {f[2]}% {f[3]}")
            except ValueError:
                pass
    return out


HEAVY = re.compile(r"bfs|mds|mdworker|spotlight|backupd|python|llama|ollama", re.I)
HEAVY_CPU = 90.0  # % CPU
GPU_BUSY = 20.0  # % Device Utilization while no benchmark process runs


def gpu_util(settle=3.0, samples=6):
    """The GPU's lowest Device Utilization % over about 3 s (macOS ioreg; None elsewhere) and the GPU's in-use system
    memory in GB, taken between benchmark processes after `settle` seconds (the reading is a recent average, so the
    process that just ended shows for a moment): a high value means another GPU user that keeps the GPU busy."""
    time.sleep(settle)
    util, mem = [], None
    for i in range(samples):
        out = sh(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator", "-w", "0"])
        u = re.search(r'"Device Utilization %"=(\d+)', out)
        m = re.search(r'"In use system memory"=(\d+)', out)
        if u:
            util.append(int(u.group(1)))
        if m:
            mem = round(int(m.group(1)) / 1e9, 2)
        if i + 1 < samples:
            time.sleep(0.5)
    return dict(util_min=min(util) if util else None, util_max=max(util) if util else None, in_use_gb=mem)


def contamination(row):
    """Why a repeat's speed is not clean: a heavy process at its start or end (>= HEAVY_CPU % CPU, or Spotlight, bfs,
    Time Machine, another Python or inference engine) or another GPU user (Device Utilization >= GPU_BUSY % between
    processes). Lighter busy processes (>= 20% CPU) are listed in the summary but kept."""
    why = [x for x in row.get("busy_start", []) + row.get("busy_end", [])
           if float(x.split()[1].rstrip("%")) >= HEAVY_CPU or HEAVY.search(x.split(None, 2)[2])]
    for k in ("gpu_start", "gpu_end"):
        u = (row.get(k) or {}).get("util_min")
        if u is not None and u >= GPU_BUSY:
            why.append(f"{k} GPU {u}%")
    return why


_RU = ("user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size phys_footprint "
       "proc_start_abstime proc_exit_abstime child_user_time child_system_time child_pkg_idle_wkups "
       "child_interrupt_wkups child_pageins child_elapsed_abstime diskio_bytesread diskio_byteswritten "
       "cpu_time_qos_default cpu_time_qos_maintenance cpu_time_qos_background cpu_time_qos_utility "
       "cpu_time_qos_legacy cpu_time_qos_user_initiated cpu_time_qos_user_interactive billed_system_time "
       "serviced_system_time logical_writes lifetime_max_phys_footprint instructions cycles billed_energy "
       "serviced_energy interval_max_phys_footprint runnable_time").split()


def footprint_gb():
    """macOS process footprint (Activity Monitor's Memory) now and the process's peak, in GB; None elsewhere."""
    class RU(ctypes.Structure):  # rusage_info_v4
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in _RU]
    try:
        ru = RU()
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(ru)) != 0:
            return None, None
        return ru.phys_footprint / 1e9, ru.lifetime_max_phys_footprint / 1e9
    except OSError:
        return None, None


def prompt_lines(files):
    """The prompts of a comma list of JSON-lines files; `set` = the file's name without .jsonl."""
    return [dict(json.loads(line), set=Path(f).stem) for f in files.split(",") for line in open(f) if line.strip()]


T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086)  # two-sided 95% t quantiles, 1 to 20 degrees of freedom


def mean_ci(xs):
    """Mean and its 95% t interval (None for fewer than two values)."""
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None, None
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    h = (T95[len(xs) - 2] if len(xs) - 1 <= len(T95) else 1.96) * sd / len(xs) ** 0.5
    return m, m - h, m + h


def records_text(tok, render, n_tokens, seed):
    """A chat prompt of at most n_tokens tokens (as rendered by `render`, the chat template) and close to it: numbered
    records with random codes and values, then a question about the middle one; `seed` gives other records."""
    rng = random.Random(seed)
    tag = "%012x" % rng.getrandbits(48)
    lines = []

    def text():
        return ("Use the following independent records to answer the question.\n<records>\n" + "".join(lines)
                + f"</records>\nWhat is the value of record r{tag}_{len(lines) // 2}? Answer with the number only.")

    count = lambda: len(tok.encode(render(text()), add_special_tokens=False))
    while count() < n_tokens:  # add records in blocks of 16, then take them back one by one
        lines += [f"Record r{tag}_{len(lines) + i}: code {rng.randrange(10**8, 10**9)}; value "
                  f"{rng.randrange(1000, 10000)}.\n" for i in range(16)]
    while len(lines) > 1 and count() > n_tokens:
        lines.pop()
    return text()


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
    import adapters
    from adapters import model as adapter
    from engine import prefill
    from offload import Offload
    mode, *flags = a.one.split(":")
    if mode not in ("turbo", "resident"):
        raise SystemExit(f"unknown run {a.one!r}: turbo:GiB[:flags] or resident[:flags]")
    if not adapters.for_model(a.pkg).OFFLOAD:
        return one_engine(a, mode, flags)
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
    for it in prompt_lines(a.prompts):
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


ENGINE_FLAGS = ("draft", "even", "tables", "think", "nopipe")  # Gemma 4 / Qwen4 MoE run flags


def check_engine_run(run):
    """Reject a malformed Gemma 4 / Qwen4 MoE run before any process starts."""
    mode, *flags = run.split(":")
    if mode not in ("turbo", "resident") or (mode == "turbo" and not flags):
        raise SystemExit(f"unknown run {run!r}: turbo:GiB[:flags] or resident[:flags]")
    if mode == "turbo":
        try:
            float(flags.pop(0))
        except ValueError:
            raise SystemExit(f"unknown run {run!r}: turbo:GiB[:flags] or resident[:flags]")
    if set(flags) - set(ENGINE_FLAGS):
        raise SystemExit(f"unknown flags {sorted(set(flags) - set(ENGINE_FLAGS))} in run {run!r} for this model: "
                         f"{', '.join(ENGINE_FLAGS)}")


def one_engine(a, mode, flags):
    """Gemma 4 / Qwen4 MoE: one setting in this process through the engine, as generate.py and server.py run it."""
    check_engine_run(a.one)
    import mlx.core as mx
    from engine import Engine
    gb = float(flags.pop(0)) if mode == "turbo" else None
    if "nopipe" in flags:
        os.environ["RAON_PLAIN_PIPELINE"] = "0"
    t0 = time.perf_counter()
    eng = Engine(model=a.pkg, expert_cache_gb=gb, prefill_chunk=a.prefill_chunk, enable_thinking="think" in flags,
                 draft="draft" in flags, cache_split="even" if "even" in flags else None,
                 resident_tables="tables" in flags)
    print("LOAD " + json.dumps(dict(run=a.one, load_s=time.perf_counter() - t0, active_gb=mx.get_active_memory() / 1e9,
                                    tables_on_disk=bool(eng.disk_embedding), pipeline=eng._pipeline_ok(),
                                    cache_split=getattr(eng.off, "cache_split", None),
                                    cache_slots=sum(getattr(eng.off, "caps", []) or [0]) or None)), flush=True)

    def ask(text, max_new):
        eng.reset()  # a new conversation; the expert cache stays warm
        r = eng.chat([{"role": "user", "content": text}], max_tokens=max_new)
        st = eng.off.stats()
        eos = r["finish_reason"] == "stop"  # no stop strings here: the end-of-sequence token, also generated
        return dict(n_prompt=r["prompt_tokens"], n_new=r["completion_tokens"],
                    n_decode=max(r["completion_tokens"] + eos - 1, 0), decode_s=r["decode_s"],
                    prefill_s=r["prefill_s"], ttft_s=r["ttft_s"], finish=r["finish_reason"], hits=st.get("hits"),
                    access=st.get("access"), disk_reads=st.get("n_read"), skipped=st.get("dropped"),
                    peak_gb=r["peak_gb"], draft_rounds=r.get("draft_rounds"), draft_plain=r.get("draft_plain_tokens"),
                    text=r["text"])

    for it in prompt_lines(a.prompts):
        if "user" not in it:
            raise SystemExit(f"{it['set']}: no user text (field 'user') for this model")
        rec = dict(run=a.one, repeat=a.rep, id=it["id"], domain=it.get("domain"), set=it["set"],
                   **ask(it["user"], a.max_new))
        print("REC " + json.dumps(rec, ensure_ascii=False), flush=True)
    render = lambda t: eng.render([{"role": "user", "content": t}])
    for n in ([] if a.no_long else [int(x) for x in a.long.split(",")]):
        for k in range(a.long_reps):  # other records in every repeat
            text = records_text(eng.tok, render, n, seed=1_000_003 * n + 101 * a.rep + k)
            rec = dict(run=a.one, repeat=a.rep, target=n, k=k, **ask(text, 8))
            rec["prefill_tok_s"] = (rec["n_prompt"] - 1) / rec["prefill_s"] if rec["prefill_s"] else None
            print("LONG " + json.dumps(rec, ensure_ascii=False), flush=True)
    now, peak = footprint_gb()
    print("END " + json.dumps(dict(run=a.one, footprint_gb=now, footprint_peak_gb=peak)), flush=True)
    eng.close()


def main_engine(a, ad, pkg):
    """Gemma 4 / Qwen4 MoE: every setting of --runs, --repeat times, each in a fresh process."""
    files = sorted(os.path.realpath(p) for p in Path(pkg).glob("*.safetensors"))
    runs = a.runs.split(",")
    for run in runs:
        check_engine_run(run)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = dict(machine=machine(), started=time.strftime("%Y-%m-%d %H:%M:%S %z"), model=a.model, package=pkg,
                runs=runs, repeat=a.repeat, prompts=a.prompts, max_new=a.max_new, long=a.long, long_reps=a.long_reps,
                prefill_chunk=a.prefill_chunk, env={k: v for k, v in os.environ.items() if k.startswith(("RAON_", "MLX_"))})
    print(json.dumps(info["machine"], ensure_ascii=False), flush=True)
    rec_bytes = getattr(ad, "TURBO_CACHE_PLANS_FOR", (0, 0, 4_700_160))[2]
    info["ssd"] = None if a.no_ssd else ssd(files[0], rec=rec_bytes // PAGE * PAGE)
    raw = []
    with open(out / "results.jsonl", "a") as fr:
        for rep in range(a.first_repeat, a.first_repeat + a.repeat):
            for run in runs:
                procs0, busy0, gpu0 = top_procs(), busy_procs(), gpu_util()
                if run.startswith("turbo"):
                    for f in files:  # cold OS file cache for the expert and table reads
                        residency(f, evict=True)
                print(f"[run] {run} repeat {rep + 1}/{a.first_repeat + a.repeat} {time.strftime('%H:%M:%S')}", flush=True)
                t = time.time()
                p = subprocess.run([sys.executable, __file__, "--one", run, "--pkg", pkg, "--rep", str(rep),
                                    "--prefill-chunk", str(a.prefill_chunk), "--prompts", a.prompts,
                                    "--max-new", str(a.max_new), "--long", a.long, "--long-reps", str(a.long_reps)]
                                   + (["--no-long"] if a.no_long else []), capture_output=True, text=True)
                got = {k: [json.loads(l[len(k) + 1:]) for l in p.stdout.splitlines() if l.startswith(k + " ")]
                       for k in ("REC", "LONG", "LOAD", "END")}
                for kind in ("REC", "LONG"):
                    for r in got[kind]:
                        fr.write(json.dumps(dict(r, kind=kind.lower()), ensure_ascii=False) + "\n")
                fr.flush()
                row = dict(run=run, repeat=rep, exit_code=p.returncode, wall_s=round(time.time() - t, 1),
                           recs=got["REC"], long=got["LONG"], load=(got["LOAD"] or [None])[0],
                           end=(got["END"] or [None])[0], procs_start=procs0, procs_end=top_procs(),
                           busy_start=busy0, busy_end=busy_procs(), gpu_start=gpu0, gpu_end=gpu_util())
                if p.returncode != 0:
                    row["error"] = (p.stderr or "")[-3000:]
                raw.append(row)
                rs = row["recs"]
                tps = sum(r["n_decode"] for r in rs) / max(sum(r["decode_s"] for r in rs), 1e-9)
                print(f"[run] {run}: {tps:.1f} tok/s, exit {p.returncode}, busy {row['busy_start'] + row['busy_end']}, "
                      f"GPU {gpu0['util_min']}%/{row['gpu_end']['util_min']}%, excluded: {contamination(row) or 'no'}",
                      flush=True)
    info["ended"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    info["ssd_read_bytes"] = rec_bytes
    summarize_engine(info, raw, out, ad.NAME)
    failed = sorted({f"{r['run']} (repeat {r['repeat']})" for r in raw if r["exit_code"] != 0})
    if failed:
        raise SystemExit(f"failed runs: {', '.join(failed)}; errors in {out / 'summary.json'}")


def summarize_engine(info, raw, out, name):
    """summary.json and summary.md from the raw rows (one per setting and repeat, with its REC and LONG records).
    Speed aggregates use only clean repeats: exit 0, every prompt, and no heavy process or other GPU user at the start
    or end (contamination()). Excluded repeats are listed with the reason; decode tok/s over all ok repeats is kept
    beside it for comparison."""
    n_prompts = len(prompt_lines(info["prompts"]))
    sets = sorted({it["set"] for it in prompt_lines(info["prompts"])})
    tps = lambda rs: sum(r["n_decode"] for r in rs) / max(sum(r["decode_s"] for r in rs), 1e-9)
    summary = []
    for run in info["runs"]:
        rows = [r for r in raw if r["run"] == run]
        ok = [r for r in rows if r["exit_code"] == 0 and len(r["recs"]) == n_prompts]
        excluded = {r["repeat"]: contamination(r) for r in ok if contamination(r)}
        clean = [r for r in ok if r["repeat"] not in excluded]
        s = dict(run=run, repeats=len(rows), ok=len(ok), clean=len(clean), clean_repeats=[r["repeat"] for r in clean],
                 excluded=excluded, light_busy={r["repeat"]: r["busy_start"] + r["busy_end"] for r in clean
                                                if r["busy_start"] or r["busy_end"]})
        s["decode_tok_s"] = mean_ci([tps(r["recs"]) for r in clean])
        s["decode_tok_s_all_ok_repeats"] = mean_ci([tps(r["recs"]) for r in ok])
        for st in sets:
            s[f"decode_tok_s_{st}"] = mean_ci([tps([x for x in r["recs"] if x["set"] == st]) for r in clean])
        s["ttft_s_short"] = mean_ci([sum(x["ttft_s"] for x in r["recs"]) / len(r["recs"]) for r in clean])
        rounds = sum(x["draft_rounds"] or 0 for r in clean for x in r["recs"])
        plain = sum(x.get("draft_plain") or 0 for r in clean for x in r["recs"])  # the draft's fallback tokens
        s["accepted_per_round"] = (round((sum(x["n_decode"] + 1 for r in clean for x in r["recs"]) - plain) / rounds, 2)
                                   if rounds else None)
        s["draft_plain_share"] = (round(plain / sum(x["n_decode"] + 1 for r in clean for x in r["recs"]), 3)
                                  if rounds else None)
        s["peak_gb_short"] = max((x["peak_gb"] for r in ok for x in r["recs"]), default=None)  # memory: all ok repeats
        for n in sorted({x["target"] for r in ok for x in r["long"]}):
            ls = [x for r in clean for x in r["long"] if x["target"] == n]
            s[f"long_{n}"] = dict(tokens=sorted({x["n_prompt"] for x in ls}), samples=len(ls),
                                  prefill_tok_s=mean_ci([x["prefill_tok_s"] for x in ls]),
                                  ttft_s=mean_ci([x["ttft_s"] for x in ls]),
                                  peak_gb=max((x["peak_gb"] for r in ok for x in r["long"] if x["target"] == n),
                                              default=None))
        s["footprint_peak_gb"] = max((r["end"]["footprint_peak_gb"] or 0 for r in ok if r["end"]), default=None)
        acc = sum(x["access"] or 0 for r in ok for x in r["recs"])
        if acc:  # cache counts do not depend on timing: all ok repeats
            n = sum(x["n_new"] for r in ok for x in r["recs"])
            s.update(hit_rate=round(sum(x["hits"] for r in ok for x in r["recs"]) / acc, 3),
                     disk_reads_per_token=round(sum(x["disk_reads"] for r in ok for x in r["recs"]) / n, 2),
                     skipped_per_token=round(sum(x["skipped"] for r in ok for x in r["recs"]) / n, 2))
        s["load"] = ok[0]["load"] if ok else None
        summary.append(s)
    info["summary"], info["raw"] = summary, [{k: v for k, v in r.items() if k not in ("recs", "long")} for r in raw]
    (out / "summary.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    f = lambda m: "—" if not m or m[0] is None else (f"{m[0]:.1f}" if m[1] is None else f"{m[0]:.1f} [{m[1]:.1f}, {m[2]:.1f}]")
    g = lambda m: "—" if not m or m[0] is None else (f"{m[0]:.2f}" if m[1] is None else f"{m[0]:.2f} [{m[1]:.2f}, {m[2]:.2f}]")
    mc = info["machine"]
    longs = sorted({k for s in summary for k in s if k.startswith("long_")}, key=lambda k: int(k[5:]))
    lines = [f"# {name} speed — {mc['model_name']} ({mc['chip']}, {mc['memory']}, macOS {mc['macos']})", "",
             f"Model {info['model']} ({info['package']}). Measured {info['started']} to {info['ended']}; {n_prompts} "
             f"prompts ({', '.join(sets)}), greedy, up to {info['max_new']} new tokens, a new conversation each; fresh "
             f"processes per setting (interleaved). Mean [95% t interval over the clean repeats; long prompts: over all "
             f"their samples]. A repeat is excluded from the speed numbers when a heavy process (>= {HEAVY_CPU:.0f}% CPU, "
             f"Spotlight, bfs, Time Machine, another Python or inference engine) or another GPU user (>= "
             f"{GPU_BUSY:.0f}% GPU between processes) was seen at its start or end; lighter busy processes are listed "
             f"in summary.json. Decode tok/s = tokens after the first / time after the first token. TTFT = time to "
             f"the first token. Peak = MLX peak memory per request; footprint = the process's peak (macOS).", "",
             "| " + " | ".join(["run", "decode tok/s"] + [f"{st} tok/s" for st in sets] + ["TTFT short s", "accepted/round"]
                               + [f"{x} {k[5:]}{u}" for k in longs for x, u in (("prefill tok/s", ""), ("TTFT", " s"))]
                               + ["peak GB (short)", "peak GB (longest)", "footprint GB", "hit rate", "dropped/token",
                                  "clean/ok/runs", "excluded repeats", "decode tok/s incl. excluded"]) + " |",
             "|---|" + "---:|" * (3 + len(sets) + 2 * len(longs) + 5) + "---|---|---:|"]
    for s in summary:
        lines.append(f"| {s['run']} | {f(s['decode_tok_s'])} | " + " | ".join(f(s[f'decode_tok_s_{st}']) for st in sets)
                     + f" | {g(s['ttft_s_short'])} | {s['accepted_per_round'] or '—'}"
                     + (f" ({s['draft_plain_share']:.0%} plain)" if s.get('draft_plain_share') else "")
                     + "".join(f" | {f(s[k]['prefill_tok_s'])} | {g(s[k]['ttft_s'])}" if k in s else " | — | —" for k in longs)
                     + f" | {s['peak_gb_short']} | {s[longs[-1]]['peak_gb'] if longs and longs[-1] in s else '—'} | "
                     f"{round(s['footprint_peak_gb'], 2) if s['footprint_peak_gb'] else '—'} | {s.get('hit_rate', '—')} | "
                     f"{s.get('skipped_per_token', '—')} | {s['clean']}/{s['ok']}/{s['repeats']} | "
                     f"{', '.join(map(str, sorted(s['excluded']))) or 'none'} | {f(s['decode_tok_s_all_ok_repeats'])} |")
    if info.get("ssd"):
        lines += ["", f"SSD random {info['ssd_read_bytes'] / 1e6:.1f} MB reads: "
                  + ", ".join(f"{x['threads']} threads {x['GBps']} GB/s" for x in info["ssd"])]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def resummarize(dirs, out):
    """--summarize: one summary from earlier output folders of the same model and prompts (results.jsonl +
    summary.json each). A setting and repeat found in a later folder (a re-run with --first-repeat) replaces the
    earlier one."""
    import adapters
    rows, info = {}, None
    for d in map(Path, dirs):
        di = json.loads((d / "summary.json").read_text())
        info = info or dict(di, sources=[])
        info["sources"].append(str(d))
        info["runs"] += [r for r in di["runs"] if r not in info["runs"]]
        info["started"], info["ended"] = min(info["started"], di["started"]), max(info["ended"], di["ended"])
        recs = {}  # results.jsonl is appended to: the last record of a prompt wins
        for l in open(d / "results.jsonl"):
            if l.strip():
                x = json.loads(l)
                recs[(x["kind"], x["run"], x["repeat"], x.get("set"), x.get("id"), x.get("target"), x.get("k"))] = x
        for r in di["raw"]:
            key = (r["run"], r["repeat"])
            rows[key] = dict(r, source=str(d),
                             recs=[x for x in recs.values() if x["kind"] == "rec" and (x["run"], x["repeat"]) == key],
                             long=[x for x in recs.values() if x["kind"] == "long" and (x["run"], x["repeat"]) == key])
    info.pop("summary", None)
    ad = adapters.for_model(info["model"])
    info.setdefault("ssd_read_bytes", getattr(ad, "TURBO_CACHE_PLANS_FOR", (0, 0, 4_700_160))[2])
    out.mkdir(parents=True, exist_ok=True)
    summarize_engine(info, sorted(rows.values(), key=lambda r: (r["repeat"], info["runs"].index(r["run"]))), out,
                     ad.NAME)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--runs", default="turbo:8,turbo:4,resident",
                    help="comma list of turbo:CACHE_GB[:head][:draft][:scratch][:even] (head = two-stage output head, draft = "
                         "DFlash2 speculative decoding, scratch = prompt mode scratch, even = even cache split) or resident[:head][:draft]")
    ap.add_argument("--prompts", default=str(HERE / "bench_prompts.jsonl"),
                    help="comma list of prompt files (JSON lines: id; Raon-1 mini: input_ids with the chat template "
                         "applied, max_new; Gemma 4 and Qwen4 MoE: user, the user message)")
    ap.add_argument("--model", default=None, help="Hugging Face repo id or local folder (required, as for generate.py)")
    ap.add_argument("--max-new", type=int, default=None,
                    help="Gemma 4 and Qwen4 MoE: new tokens per prompt (default 256; Raon-1 mini: the file's max_new)")
    ap.add_argument("--repeat", type=int, default=1, help="Gemma 4 and Qwen4 MoE: processes per setting (default 1)")
    ap.add_argument("--long", default="2048,8192",
                    help="Gemma 4 and Qwen4 MoE: long prompt lengths in tokens (comma list; default 2048,8192)")
    ap.add_argument("--long-reps", type=int, default=2, help="Gemma 4 and Qwen4 MoE: long prompts per length and process")
    ap.add_argument("--first-repeat", type=int, default=0,
                    help="Gemma 4 and Qwen4 MoE: number of the first repeat (its long prompts differ per repeat), e.g. to "
                         "run a repeat again")
    ap.add_argument("--rep", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--summarize", default=None,
                    help="Gemma 4 and Qwen4 MoE: comma list of earlier --out folders (same model and prompts) to summarize "
                         "again into --out without running; a later folder's setting and repeat (a re-run) replaces "
                         "an earlier one")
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
    if a.summarize:
        return resummarize(a.summarize.split(","), Path(a.out))
    if a.one:
        return one(a)
    if not a.model:
        ap.error("--model is required (e.g. KRAFTON/Raon-1-mini-mlx)")
    import adapters, engine
    model = a.model
    ad = adapters.for_model(model)
    pkg = engine.model_dir(model, ad.REVISION if model.lower() == ad.REPO.lower() else None, ad)
    if not ad.OFFLOAD:
        a.model, a.max_new = model, a.max_new or 256
        return main_engine(a, ad, pkg)
    expert_files = sorted(str(p) for p in Path(pkg).glob("model-*.safetensors"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = dict(machine=machine(), started=time.strftime("%Y-%m-%d %H:%M:%S %z"), runs=a.runs.split(","))
    print(json.dumps(info["machine"], ensure_ascii=False), flush=True)
    info["ssd"] = None if a.no_ssd else ssd(os.path.realpath(expert_files[0]))
    summary = []
    n_prompts = len(prompt_lines(a.prompts))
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
    failed = [s["run"] for s in summary if s["exit_code"] != 0 or not s["ok"]]
    if failed:
        raise SystemExit(f"failed runs: {', '.join(failed)}; errors in {out / 'summary.json'}")


if __name__ == "__main__":
    main()
