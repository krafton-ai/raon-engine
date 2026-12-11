"""Raon-1 mini on a small Mac: routed experts on disk, a user-sized expert cache in memory.

  python generate.py --model KRAFTON/Raon-1-mini-mlx --prompt "question"   # one answer and exit (8 GiB expert cache)
  python generate.py --model KRAFTON/Raon-1-mini-mlx                       # chat: only new text is prefilled
  python generate.py --model KRAFTON/Raon-1-mini-mlx --expert-cache-gb 6 --prompt "..."
  python generate.py --model mlx-community/gemma-4-26b-a4b-it-4bit --expert-cache-gb 8 --draft

Chat commands: /reset forgets the conversation, /exit (or an empty line) quits.
--model is required. First run downloads the model from Hugging Face (Raon-1 mini: 18.7 GB); the experts are read from it directly
(no second copy). --model also takes Gemma 4 and Qwen4 MoE, which run fully in memory, or with their experts on disk
when --expert-cache-gb is given (--resident-tables, --cache-split and --draft apply to them too; --thinking switches
thinking on through their chat template). For an HTTP API use server.py.
See README.md and docs/usage.md."""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import CACHE_GB, EFFORTS, PREFILL_CHUNK, PROMPT_CACHE_GB, REPO, REVISION, Engine
from engine import validate_seed, validate_top_k
from offload import CACHE_SPLITS, PROMPT_MODES


def nonneg(cast):
    def f(v):
        x = cast(v)
        if not x >= 0:
            raise argparse.ArgumentTypeError(f"must be >= 0: {v}")
        return x
    return f


def positive_int(v):
    x = int(v)
    if x < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1: {v}")
    return x


def add_engine_args(ap):
    ap.add_argument("--model", required=True,
                    help="Hugging Face repo id or a local model folder (required): Raon-1 mini (KRAFTON/Raon-1-mini-mlx), "
                         "Gemma 4 (mlx-community/gemma-4-26b-a4b-it-4bit) or Qwen4 MoE (mlx-community/Qwen4-35B-A3B-4bit-text) "
                         "(fully in memory unless --expert-cache-gb is given; the head options are Raon-1 mini's, --draft "
                         "uses a public draft for these)")
    ap.add_argument("--revision", default=None, help=f"default: the pinned revision for Raon-1 mini ({REVISION[:8]}) and the default "
                                                     f"Gemma 4 and Qwen4 repos, else the latest")
    ap.add_argument("--expert-cache-gb", type=nonneg(float), default=None,
                    help=f"memory for cached experts in GiB. Raon-1 mini: {', '.join(map(str, CACHE_GB))} (default 8; all "
                         "experts = 13.5; 8 needs about 14 GB in all). Gemma 4 26B-A4B and Qwen4 MoE: experts on disk "
                         "with a cache of this size, from 8 experts per layer up to all experts (12.0 and 16.9 GiB); "
                         "unset = fully in memory")
    ap.add_argument("--resident-tables", action="store_true",
                    help="Qwen4 MoE with --expert-cache-gb: keep the token embedding and the n-gram PLE tables in "
                         "memory (11.0 GiB more) instead of reading their rows from disk; same outputs")
    ap.add_argument("--cache-split", choices=CACHE_SPLITS, default=None,
                    help="how the expert cache is split over the MoE layers: plan (default) = more slots where "
                         "misses weigh more, made per cache size from routing statistics (Raon-1 mini: every size; "
                         "Gemma 4 26B-A4B: 4 and 8 GiB; Qwen4 35B-A3B: 4, 6, 8 and 10 GiB; other sizes even); "
                         "even = the same number per layer")
    ap.add_argument("--prefill-chunk", type=nonneg(int), default=PREFILL_CHUNK, help="prompt tokens per prefill piece (0 = all at once)")
    ap.add_argument("--thinking", action="store_true", help="let the model think first (default off)")
    ap.add_argument("--prompt-mode", choices=PROMPT_MODES, default=None,
                    help="how prompts reach the experts: pool = cached experts computed in place, the next "
                         "layer's read ahead (Raon-1 mini's default); scratch = through a buffer of all experts (about "
                         "0.9 GB more memory, faster long prompts; the only choice for the other models); "
                         "same outputs")
    ap.add_argument("--two-stage-head", action="store_true",
                    help="output head in two stages: a 2-bit head picks candidates, the exact head scores them")
    ap.add_argument("--prompt-cache-gb", type=nonneg(float), default=PROMPT_CACHE_GB,
                    help="with --draft: freed MLX buffers kept while a prompt is processed (more = slightly faster long "
                         "prompts, more memory; the model package's own cap is 4)")
    ap.add_argument("--draft", action="store_true",
                    help="speculative decoding: Raon-1 mini with its DFlash2 draft (each request processes its whole prompt); Gemma 4 "
                         "26B-A4B with z-lab's DFlash draft and Qwen4 35B-A3B with RadixArk's DFlash2 draft, greedy "
                         "requests only (downloaded on first use)")
    ap.add_argument("--draft-packed-codebooks", metavar="DIRECTORY",
                    help="use lossless compressed DFlash2 weights with --draft")
    ap.add_argument("--relaxed-acceptance", type=float, default=None, metavar="TAU",
                    help="Raon-1 mini with --draft, sampled requests: also accept a proposed token whose probability is "
                         "at least TAU (e.g. 0.2). Faster, but changes the output distribution (less exact)")
    ap.add_argument("--sampled-draft-reentry", action="store_true",
                    help="resume DFlash2 earlier after partial acceptance in sampled generation; same-seed output may change")
    ap.add_argument("--draft-request-consensus", action="store_true",
                    help="reuse verified request-local continuations in long greedy decoding with packed codebooks")
    ap.add_argument("--early-expert-reads", action="store_true", dest="retired_slot_reads",
                    help="submit SSD expert reads earlier in long greedy draft decoding")
    output_head = ap.add_mutually_exclusive_group()
    output_head.add_argument("--metal-greedy-head", action="store_true",
                    help="reduce long greedy DFlash2 verification to token IDs (native build required)")
    output_head.add_argument("--partitioned-head", metavar="FILE",
                             help="use a losslessly repacked MXFP8 output head with --draft")
    ap.add_argument("--reasoning-effort", default=None, choices=EFFORTS,
                    help="none (thinking off), low, medium, high, xhigh or max; default: the model's (high)")


def engine_from(a):
    return Engine(model=a.model, revision=a.revision, expert_cache_gb=a.expert_cache_gb,
                  prefill_chunk=a.prefill_chunk, enable_thinking=a.thinking,
                  reasoning_effort=a.reasoning_effort, two_stage_head=a.two_stage_head, draft=a.draft, prompt_cache_gb=a.prompt_cache_gb,
                  prompt_mode=a.prompt_mode, cache_split=a.cache_split, draft_packed_codebooks=a.draft_packed_codebooks,
                  draft_request_consensus=a.draft_request_consensus, retired_slot_reads=a.retired_slot_reads,
                  metal_greedy_head=a.metal_greedy_head, partitioned_head=a.partitioned_head,
                  sampled_draft_reentry=a.sampled_draft_reentry, resident_tables=a.resident_tables,
                  relaxed_acceptance=a.relaxed_acceptance)


def show(r):
    draft = f", {r['accepted_length']} per draft call" if r.get("accepted_length") else ""
    print(f"\n[prompt {r['prompt_tokens']} tok (reused {r['reused_tokens']}, prefilled {r['prefilled_tokens']} in "
          f"{r['prefill_s']:.2f} s, first token {r['ttft_s']:.2f} s) | decode {r['completion_tokens']} tok "
          f"{r['decode_tok_s']} tok/s{draft} | hit "
          f"{r['hit_rate']}, disk reads {r['disk_reads_per_token']}/tok, skipped {r['skipped_per_token']}/tok | "
          f"peak {r['peak_gb']} GB]", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    add_engine_args(ap)
    ap.add_argument("--prompt")
    ap.add_argument("--system", help="system message for the conversation")
    ap.add_argument("--max-tokens", type=positive_int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0, help="limit sampling to the top k tokens (0 disables the limit)")
    ap.add_argument("--seed", type=int, default=None, help="sampling seed (default: random)")
    a = ap.parse_args()
    try:
        validate_top_k(a.top_k)
        validate_seed(a.seed)
    except ValueError as e:
        ap.error(str(e))
    try:
        eng = engine_from(a)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    out = lambda s: print(s, end="", flush=True)
    base = [{"role": "system", "content": a.system}] if a.system else []
    gen = dict(max_tokens=a.max_tokens, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, seed=a.seed, on_text=out)
    if a.prompt is not None:
        show(eng.chat(base + [{"role": "user", "content": a.prompt}], **gen))
        return
    history = list(base)
    print("[chat] /reset = new conversation, /exit or empty line = quit", file=sys.stderr)
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if not q or q == "/exit":
            break
        if q == "/reset":
            history = list(base)
            eng.reset()
            print("[conversation cleared]", file=sys.stderr)
            continue
        history.append({"role": "user", "content": q})
        r = eng.chat(history, **gen)
        history.append({"role": "assistant", "content": r["text"]})
        show(r)


if __name__ == "__main__":
    main()
