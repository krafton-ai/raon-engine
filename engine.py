"""Engine shared by generate.py and server.py: model download, expert offload, one conversation's KV cache.

The model family comes from the package's config.json (adapters.for_model): Raon-1 mini runs with the expert offload
and its optional draft and head; Gemma 4 and Qwen4 MoE run fully in memory with their MLX model code, or with the
expert offload when an expert cache size is given.

A request is rendered with the chat template. If the text starts with the text already in the KV cache (the previous
turn: prompt, answer, end-of-turn marker), only the rest is prefilled; otherwise the cache is rebuilt. The
linear-attention layers keep a running state that cannot be rewound, so reuse is prefix-only."""
import copy, json, os, sys, time
from contextlib import nullcontext
from pathlib import Path
import mlx.core as mx
from mlx_lm.models.cache import (ArraysCache, KVCache, RotatingKVCache, can_trim_prompt_cache,
                                  trim_prompt_cache)
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapters
from adapters import model as adapter
from embedding import use_disk_embedding
from offload import Offload
import specdec

__version__ = "0.1.0"
REPO, REVISION, EFFORTS = adapter.REPO, adapter.REVISION, adapter.EFFORTS  # Raon-1 mini
CACHE_GB = tuple(sorted(adapter.TURBO_CACHE_PLANS))  # expert cache sizes in GiB
eval_cache_per_layer = adapter.eval_cache_per_layer
RAON_ONLY = ("draft", "two_stage_head", "draft_packed_codebooks", "draft_request_consensus", "retired_slot_reads",
             "metal_greedy_head", "partitioned_head", "sampled_draft_reentry", "relaxed_acceptance")
PREFILL_CHUNK = 8192
PROMPT_CACHE_GB = 0.25  # with --draft: freed MLX buffers kept while a prompt is processed (the package's own cap is 4)
MAX_TOP_K = 64


def validate_top_k(top_k):
    if type(top_k) is not int or not 0 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between 0 and {MAX_TOP_K}")


def validate_seed(seed):
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError("seed must be an integer between 0 and 2**63 - 1")


def model_dir(name, revision, ad=adapter):
    if Path(name).is_dir():
        return str(Path(name).resolve())
    if name.startswith((".", "/", "~")) or name.count("/") != 1:
        raise FileNotFoundError(f"model folder not found: {name}")
    from huggingface_hub import snapshot_download
    size = f", {ad.SIZE_GB} GB" if ad is adapter or name.lower() == ad.REPO.lower() else ""
    print(f"[model] {name}@{(revision or 'main')[:8]} (downloaded on first use{size})", file=sys.stderr)
    return snapshot_download(name, revision=revision, allow_patterns=ad.PATTERNS)


def step_marks(cache):
    """What one decode step changes in each layer's cache, to undo it (undo_step), or None for a cache of another kind:
    a KV cache's position (trim(1) moves it back; the step's key and value are overwritten later; a sliding window's
    entry that the step overwrote is the oldest, outside every later window), a recurrent cache's state arrays (a step
    replaces them, it does not change them in place)."""
    marks = []
    for c in cache:
        for c in getattr(c, "caches", (c,)):  # CacheList: Qwen4 MoE's attention layers
            if isinstance(c, ArraysCache):
                marks.append((c, list(c.cache)))
            elif type(c) in (KVCache, RotatingKVCache) and getattr(c, "keep", 0) == 0:
                marks.append((c, None))
            else:
                return None
    return marks


def undo_step(marks):
    for c, arrays in marks:
        if arrays is None:
            c.trim(1)
        else:
            c.cache[:] = arrays


def held(text, stop):
    """How many characters at the end of text could still begin a stop string (to be held back from streaming)."""
    for k in range(min(len(text), max((len(x) for x in stop), default=1) - 1), 0, -1):
        tail = text[-k:]
        if any(x.startswith(tail) for x in stop):
            return k
    return 0


def incremental_decoder(tok):
    """A function id -> new text (None while a character is incomplete) for a byte-level tokenizer whose decode adds
    nothing (no space clean-up), whose pieces then join to the same text as decode; None for other tokenizers."""
    try:
        from tokenizers.decoders import ByteLevel, DecodeStream
    except ImportError:
        return None
    backend = getattr(tok, "backend_tokenizer", None) or getattr(getattr(tok, "_tokenizer", None), "backend_tokenizer", None)
    hf = getattr(tok, "_tokenizer", tok)
    if getattr(hf, "clean_up_tokenization_spaces", None) is not False or not isinstance(getattr(backend, "decoder", None), ByteLevel):
        return None
    stream = DecodeStream(skip_special_tokens=False)
    return lambda token: stream.step(backend, token)


class Resident:
    """Stands in for the expert offload when the whole model is in memory: nothing is read from disk."""
    plain_decode = plain_pipeline = defer_slot_write_fence = verifying = False
    beta = None

    def keep_rows(self, n):
        pass

    def reset_stats(self):
        pass

    def stats(self):
        return dict(hit_rate=1.0, n_read=0, dropped=0)

    def complete_plain_token(self):
        pass

    def drop_token(self):
        pass

    def finish(self):
        pass

    def close(self):
        pass


def prefill(model, ids, cache, chunk, spec=None):
    """Prompt in pieces of `chunk` tokens. Each piece reads the experts it uses again, so small pieces are slower
    and save little memory. Only the caches are evaluated: the prompt's logits are never computed. A last piece of
    one token is joined to the one before (a one-token call would take the decode path). spec: the speculative
    decoder whose draft reads the pieces' hidden states."""
    prefill_rows(model, [ids], cache, chunk, spec)


def prefill_rows(model, rows, cache, chunk, spec=None):
    length = len(rows[0])
    step = chunk if chunk and chunk > 0 else length
    starts = list(range(0, length, step))
    if len(starts) > 1 and length - starts[-1] == 1:
        starts.pop()
    for i, j in zip(starts, starts[1:] + [length]):
        with spec.capture() if spec else nullcontext():
            model(mx.array([row[i:j] for row in rows]), cache=cache)
        mx.eval([c.state for c in cache], spec.feed() if spec else [])


def filter_batch_cache(cache, keep):
    """Keep the batch rows `keep` of a Raon-1 mini cache, in place. Returns False and changes nothing when a layer's
    cache is of a type this does not know (the caller then keeps computing the finished rows)."""
    size = None
    for c in cache:
        if type(c) is KVCache:
            rows = None if c.keys is None else c.keys.shape[0]
        elif type(c) is ArraysCache or type(c).__name__ == "EffortCache" and isinstance(c, ArraysCache):
            sizes = {a.shape[0] for a in c.cache if a is not None}
            rows = sizes.pop() if len(sizes) == 1 else None
            # The batch-wide alpha of shape (1,) is kept as is; a per-row alpha must have one value per row.
            if hasattr(c, "alpha") and c.alpha.shape[0] not in (1, rows):
                return False
        else:
            return False
        if rows is None or size not in (None, rows):
            return False
        size = rows
    idx = mx.array(keep)
    for c in cache:
        if type(c) is KVCache:
            # Every row is at the same position (offset) and MLA has no RoPE, so only the batch axis changes.
            c.keys, c.values = c.keys[idx], c.values[idx]
        elif hasattr(c, "alpha") and c.alpha.shape[0] == 1:
            # EffortCache.filter would index the batch-wide alpha of shape (1,) with row numbers.
            ArraysCache.filter(c, idx)
        else:
            c.filter(idx)
    mx.eval([c.state for c in cache])
    return True


def effort_error(effort, efforts):
    """The message for a reasoning effort the loaded model does not take."""
    return (f"unknown reasoning effort {effort!r}; this model accepts: {', '.join(efforts)}"
            + (" (thinking off)" if tuple(efforts) == ("none",) else ""))


class Engine:
    """expert_cache_gb: memory of the expert cache in GiB. Raon-1 mini: 4 to 10 (default 8). Gemma 4 26B-A4B and Qwen4
    MoE: None (default) runs them fully in memory; a size from top_k experts per layer up to all experts turns the
    expert offload on (prompt mode scratch; the slots split by the model's plan where it has one: Gemma 4 26B-A4B 4 and
    8 GiB, Qwen4 35B-A3B 4, 6, 8 and 10 GiB; other sizes evenly), and Qwen4 MoE's token embedding and n-gram PLE
    tables are then read from disk unless resident_tables.
    prompt_mode defaults to pool for Raon-1 mini and scratch for the others; cache_split to plan ("even": the same
    number of slots in every layer)."""

    def __init__(self, model, revision=None, expert_cache_gb=None, prefill_chunk=PREFILL_CHUNK,
                 enable_thinking=False, fill=True, reasoning_effort=None, two_stage_head=False, draft=False,
                 prompt_mode=None, prompt_cache_gb=PROMPT_CACHE_GB, cache_split=None, draft_packed_codebooks=None,
                 draft_request_consensus=False, retired_slot_reads=False, metal_greedy_head=False,
                 partitioned_head=None, sampled_draft_reentry=False, resident_tables=False, relaxed_acceptance=None):
        self.ad = ad = adapters.for_model(model, revision)
        if ad.OFFLOAD:  # Raon-1 mini
            expert_cache_gb = 8 if expert_cache_gb is None else expert_cache_gb
            prompt_mode, cache_split = prompt_mode or "pool", cache_split or "plan"
        else:
            prompt_mode, cache_split = prompt_mode or "scratch", cache_split or "plan"
            if expert_cache_gb is not None:
                if not getattr(ad, "EXPERT_OFFLOAD", False):
                    raise ValueError(f"{ad.NAME} has no expert offload: leave the expert cache size unset")
                if prompt_mode != "scratch":
                    raise ValueError(f"{ad.NAME} expert offload: prompt mode scratch only")
        if expert_cache_gb is not None and float(expert_cache_gb).is_integer():
            expert_cache_gb = int(expert_cache_gb)
        self.offload = offload = ad.OFFLOAD or expert_cache_gb is not None
        if resident_tables and (ad.OFFLOAD or not offload or not hasattr(ad, "use_disk_tables")):
            raise ValueError("resident_tables: only for Qwen4 MoE with an expert cache size")
        if revision is None and (ad is adapter or model.lower() == ad.REPO.lower()):
            revision = ad.REVISION  # Raon-1 mini (any repo, as before) and the default repos: the pinned revision
        if not ad.OFFLOAD:
            given = dict(draft=draft if not hasattr(ad, "draft_hooks") else False,
                         two_stage_head=two_stage_head, draft_packed_codebooks=draft_packed_codebooks,
                         draft_request_consensus=draft_request_consensus, retired_slot_reads=retired_slot_reads,
                         metal_greedy_head=metal_greedy_head, partitioned_head=partitioned_head,
                         sampled_draft_reentry=sampled_draft_reentry, relaxed_acceptance=relaxed_acceptance)
            used = [k for k in RAON_ONLY if given[k] not in (None, False)]
            if used:
                raise ValueError(f"{', '.join(used)}: only for {adapter.NAME}, not {ad.NAME}")
        if relaxed_acceptance is not None and not draft:
            raise ValueError("relaxed acceptance requires draft decoding")
        if sampled_draft_reentry and not draft:
            raise ValueError("sampled draft reentry requires draft decoding")
        if draft_request_consensus and draft_packed_codebooks is None:
            raise ValueError("request-local draft reuse requires packed DFlash2 codebooks")
        if metal_greedy_head and partitioned_head is not None:
            raise ValueError("Select one Metal output head")
        if (metal_greedy_head or partitioned_head is not None) and not draft:
            raise ValueError(f"the {'Metal greedy head' if metal_greedy_head else 'partitioned head'} requires draft decoding")
        if retired_slot_reads and not draft:
            raise ValueError("early expert reads require draft decoding")
        if ((draft_request_consensus or retired_slot_reads)
                and (mx.__version__ != "0.32.4" or mx.default_device() != mx.gpu)):
            raise ValueError("request-local draft reuse and early expert reads require MLX 0.32.4 with the Metal GPU")
        if draft_packed_codebooks is not None:
            if not draft:
                raise ValueError("packed DFlash2 codebooks require draft decoding")
            if not (Path(draft_packed_codebooks) / "verification.json").is_file():
                raise ValueError(f"packed DFlash2 codebooks not found (no verification.json): {draft_packed_codebooks}")
            if mx.default_device() != mx.gpu:
                raise ValueError("packed DFlash2 codebooks require the Metal GPU")
        if ad.OFFLOAD and expert_cache_gb not in CACHE_GB:
            raise ValueError(f"expert cache size must be one of {', '.join(map(str, CACHE_GB))} GiB, got {expert_cache_gb}")
        if reasoning_effort is not None and reasoning_effort not in ad.EFFORTS:
            raise ValueError(effort_error(reasoning_effort, ad.EFFORTS))
        self.prefill_chunk = prefill_chunk
        self.enable_thinking = enable_thinking
        self.default_effort = self.effort = reasoning_effort  # None: the model's default effort (high)
        self.pkg = model_dir(model, revision, ad)
        self.model_id = ad.MODEL_ID if ad is adapter else Path(model.rstrip("/")).name.lower()
        projection = None
        if metal_greedy_head:
            from adapters.verify_greedy_head import load_projection

            projection = load_projection(self.pkg)
        if partitioned_head is not None:
            from adapters.verify_greedy_head import check_checkpoint

            check_checkpoint(self.pkg)
        mx.set_cache_limit(256 * 2**20)
        t0 = time.perf_counter()
        # the offload swaps the experts out before anything is evaluated: load lazily so they are never read
        self.model, self.tok = ad.load(self.pkg) if ad.OFFLOAD or not offload else ad.load(self.pkg, lazy=True)
        self.G = type(self.model).__init__.__globals__
        ad.eval_cache_per_layer(self.model)
        if ad.OFFLOAD:
            self.disk_embedding = use_disk_embedding(self.model, self.pkg)  # 1.24 GiB less memory, same outputs
            if (metal_greedy_head or partitioned_head is not None) and not self.disk_embedding:
                raise ValueError("The Metal greedy head requires disk-backed embeddings")
            self.off = Offload(self.model, self.pkg, expert_cache_gb, fill=fill, prompt_mode=prompt_mode,
                               cache_split=cache_split, ad=ad, plain_decode=not draft and self.disk_embedding)
        elif offload:
            if not ad.moe_layers(self.model):
                raise ValueError(f"this {ad.NAME} model has no routed experts: leave the expert cache size unset")
            # Qwen4 MoE: the token embedding and the n-gram PLE tables are read from disk too (11.0 GiB less memory)
            self.disk_embedding = (not resident_tables and hasattr(ad, "use_disk_tables")
                                   and ad.use_disk_tables(self.model, self.pkg))
            self.off = Offload(self.model, self.pkg, expert_cache_gb, fill=fill, prompt_mode=prompt_mode,
                               cache_split=cache_split, ad=ad)
        else:
            self.disk_embedding, self.off = False, Resident()
        self.two_stage_head, self.gen, self.spec = two_stage_head, None, None
        if draft and not ad.OFFLOAD:  # a public draft: True = the family's default, or a repo id / folder
            name, rev = (ad.DRAFT_REPO, ad.DRAFT_REVISION) if draft is True else (draft, None)
            self.spec = specdec.Speculator(self.model, ad, model_dir(name, rev, ad))
        if two_stage_head:  # output head: a 2-bit first stage picks candidates, the exact head scores them
            adapter.enable_two_stage_head(self.G, self.model, self.pkg)
            if not draft:
                from adapters.two_stage_head_selection import use_bf16_two_stage_selection

                use_bf16_two_stage_selection(self.G, self.model, legacy_only=True)
        if draft and ad.OFFLOAD:  # Raon-1 mini: its DFlash2 draft; a small prompt_cache_gb keeps the process smaller
            try:
                self.gen = adapter.draft_generator(
                    self.G, self.model, self.pkg, offload=True, prompt_cache_gb=prompt_cache_gb,
                    offloader=self.off, disk_embedding=self.disk_embedding, greedy_projection=projection,
                    partitioned_head=partitioned_head,
                )
            except BaseException:
                self.off.close()
                raise
        if draft_packed_codebooks is not None:
            from adapters.draft_codebook_pages import load_packed_codebooks

            try:
                load_packed_codebooks(self.gen.draft, draft_packed_codebooks)
                if self.disk_embedding and mx.__version__ == "0.32.4":
                    from adapters.draft_context_overlap import use_greedy_context_overlap

                    use_greedy_context_overlap(
                        self.gen, prefill_package=self.G if draft_request_consensus or retired_slot_reads else None,
                    )
                if draft_request_consensus and self.disk_embedding:
                    from adapters.draft_request_consensus import use_request_consensus

                    use_request_consensus(self.gen)
            except BaseException:
                self.off.close()
                raise
        if relaxed_acceptance is not None:  # opt-in: sampled requests only, changes the output distribution; installed before
            # the reentry wrapper so that one still counts accepted tokens (it replaces the sampled verify kernels)
            from adapters.relaxed_acceptance import use_relaxed_acceptance

            use_relaxed_acceptance(self.gen, self.G, relaxed_acceptance)
        if sampled_draft_reentry:
            from adapters.draft_fallback_reentry import use_recent_acceptance_reentry

            use_recent_acceptance_reentry(self.gen)
        if retired_slot_reads and self.disk_embedding:
            from adapters.verify_retired_slots import use_retired_slot_reads

            use_retired_slot_reads(self.gen, self.off)
        # with the draft, a later turn reuses the earlier conversation's cache (not with the opt-in draft options that
        # keep request-local state); RAON_DRAFT_REUSE=0 turns this off
        self.prompt_mark = None
        if (self.gen is not None and os.environ.get("RAON_DRAFT_REUSE", "1") != "0"
                and draft_packed_codebooks is None and not sampled_draft_reentry and not retired_slot_reads):
            from adapters.draft_resume import PromptMark

            self.prompt_mark = PromptMark(self.gen)
        if ad.OFFLOAD and os.environ.get("RAON_ATTENTION_SUBMIT", "1") != "0":
            from adapters.attention_submit import use_attention_submit

            use_attention_submit(self.G)  # plain decoding only (see _tokens); RAON_ATTENTION_SUBMIT=0: off
        self.eos = set(self.tok.eos_token_ids)
        self._check_effort(reasoning_effort)
        self.end_of_turn = ad.end_of_turn(self.tok)
        self.raw_prefix = ad.raw_prefix(self.tok)  # what a raw completion needs first (Gemma 4: <bos>)
        self.end_ids = self.encode(self.end_of_turn)
        self.reset()
        load_s, mem = time.perf_counter() - t0, mx.get_active_memory() / 1e9
        if ad.OFFLOAD:
            print(f"[Raon Engine {__version__} | load {load_s:.1f} s, memory {mem:.1f} GB, "
                  f"beta {self.off.beta}, expert cache {expert_cache_gb} GiB, prompt mode {prompt_mode}, two-stage head {'on' if two_stage_head else 'off'}, "
                  f"draft {'on' if draft else 'off'}, prefill chunk {prefill_chunk}]", file=sys.stderr)
        elif offload:
            off = self.off
            lo, hi = off.cache_range
            print(f"[Raon Engine {__version__} | {ad.NAME} expert offload | load {load_s:.1f} s, memory {mem:.1f} GB, "
                  f"beta {off.beta}, expert cache {expert_cache_gb} GiB ({sum(off.caps)} slots, "
                  f"{expert_cache_gb / hi:.0%} of all experts; allowed {lo:.4g} to {hi:.4g} GiB), prompt mode "
                  f"{prompt_mode}, cache split {off.cache_split}, embedding tables {'on disk' if self.disk_embedding else 'in memory'}, "
                  f"prefill chunk {prefill_chunk}]", file=sys.stderr)
        else:
            print(f"[Raon Engine {__version__} | {ad.NAME} in memory | load {load_s:.1f} s, memory {mem:.1f} GB, "
                  f"prefill chunk {prefill_chunk}]", file=sys.stderr)
        if self.spec is not None:
            d = self.spec.draft
            print(f"[draft {'DFlash2' if d.dflash2 else 'DFlash'}, block {d.block}, {self.spec.k} checked per call, "
                  f"target layers {list(d.layer_ids)}, "
                  f"greedy requests only]", file=sys.stderr)

    def close(self):
        """Wait for pending expert reads and close the model files."""
        self.off.close()

    def reset(self):
        """Forget the conversation (the expert cache stays warm)."""
        self.cache = self.model.make_cache()
        self.ad.set_effort(self.model, self.cache, self.effort)
        self.cache_text, self.cache_tokens, self.cache_ids = "", 0, []
        self.snap = None  # (text, ids, cache) at the end of the last chat prompt before its generation prompt
        self.draft_state = None  # with the draft: (prompt text, its ids, cache, its snapshot at the prompt's end, draft state)

    def _check_effort(self, effort):
        """Reasoning effort: none (thinking off), low, medium, high, xhigh, max, or None for the model's default.
        A model without effort steering accepts only None and none."""
        self.ad.check_effort(self.model, effort)

    def set_effort(self, effort):
        """Change the reasoning effort; the conversation's KV cache is rebuilt (an effort belongs to the cache)."""
        if effort != self.effort:
            self._check_effort(effort)
            self.effort = effort
            self.reset()

    def render(self, messages, enable_thinking=None, add_generation_prompt=True):
        kw = dict(add_generation_prompt=add_generation_prompt, tokenize=False)
        try:
            on = self.enable_thinking if enable_thinking is None else enable_thinking
            thinking = on and self.effort != "none"  # none turns thinking off
            return self.tok.apply_chat_template(messages, enable_thinking=thinking, **kw)
        except TypeError:
            return self.tok.apply_chat_template(messages, **kw)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def chat(self, messages, reasoning_effort=None, enable_thinking=None, **kw):
        """Answer an OpenAI-style message list (chat template applied). reasoning_effort: this request's effort
        (None: the engine's default); enable_thinking: this request's thinking switch (None: the engine's).
        See run() for the other arguments."""
        self.set_effort(reasoning_effort if reasoning_effort is not None else self.default_effort)
        text = self.render(messages, enable_thinking)
        mark = None
        # the next turn renders this much back unchanged (Raon-1 mini keeps no copy: its text is encoded in one piece)
        if not self.ad.OFFLOAD and messages and messages[-1].get("role") == "user":
            base = self.render(messages, enable_thinking, add_generation_prompt=False)
            if 0 < len(base) < len(text) and text.startswith(base):
                mark = len(base)
        return self.run(text, chat=True, snapshot_at=mark, **kw)

    def complete(self, prompt, reasoning_effort=None, **kw):
        """Continue raw text (no chat template), like /v1/completions."""
        self.set_effort(reasoning_effort if reasoning_effort is not None else self.default_effort)
        if self.raw_prefix and not prompt.startswith(self.raw_prefix):
            prompt = self.raw_prefix + prompt
        return self.run(prompt, chat=False, **kw)

    def run(self, *args, **kw):
        """See _run. After each request MLX's buffer cache is emptied: an idle server then holds no freed buffers (up
        to the cache limit, 1 GB with the draft). Outputs are unchanged."""
        try:
            return self._run(*args, **kw)
        finally:
            mx.clear_cache()

    def _run(self, text, chat=True, max_tokens=1024, temperature=0.0, top_p=1.0, stop=None, on_text=None, *, top_k=0,
             seed=None, snapshot_at=None):
        """Generate after `text`. If `text` starts with the text already in the KV cache, only the rest is prefilled;
        otherwise the cache is rebuilt. on_text(str) receives decoded pieces as they come. `stop`: list of strings
        that end the answer (not included). `snapshot_at`: a character offset in `text` (chat() passes where the
        generation prompt starts); a model whose cache cannot always be cut back keeps a copy of the cache there, so a
        later turn that renders this turn differently still reuses the conversation before it.
        `seed`: a sampled request draws from this seed, so the same seed and the same earlier requests give the same
        answer (the expert cache of an offloaded model depends on the earlier requests). None: random.
        Returns dict(text, finish_reason, token counts, timings, offload stats)."""
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError(f"max_tokens must be an integer >= 1, got {max_tokens!r}")
        validate_top_k(top_k)
        validate_seed(seed)
        if not text:
            raise ValueError("empty input")
        stop = [x for x in (stop or []) if x]
        mx.reset_peak_memory()
        self._t_req, self._t_first = time.perf_counter(), None
        if seed is not None:
            mx.random.seed(seed)
        if self.gen is not None:
            return self._run_draft(text, max_tokens, temperature, top_p, stop, on_text, top_k=top_k, seed=seed)
        if self.cache_text and text.startswith(self.cache_text):
            new, k = self._split_ids(text, len(self.cache_text), snapshot_at)
        else:
            new, k = self._reuse(text, snapshot_at)
        if not new:  # nothing new (same text again): rebuild so there is a token to start from
            self.reset()
            new, k = self._split_ids(text, 0, snapshot_at)
        n_reused = self.cache_tokens
        spec = self.spec if temperature <= 0 else None  # a sampled request decodes plainly
        if spec is not None:
            spec.sync(n_reused)
        try:
            t = time.perf_counter()
            if k is not None and k < len(new) and self._wants_snapshot(len(new) + max_tokens):
                if k:
                    prefill(self.model, new[:k], self.cache, self.prefill_chunk, spec)
                self.snap = (text[:snapshot_at], self.cache_ids[:n_reused] + new[:k], copy.deepcopy(self.cache))
                if len(new) - 1 > k:
                    prefill(self.model, new[k:-1], self.cache, self.prefill_chunk, spec)
            elif len(new) > 1:
                prefill(self.model, new[:-1], self.cache, self.prefill_chunk, spec)
            t_pre = time.perf_counter() - t
            return self._decode(text, chat, new, n_reused, t_pre, max_tokens, temperature, top_p, stop, on_text,
                                top_k=top_k)
        except BaseException:  # e.g. the client went away: the cache state is unknown
            self.reset()
            raise

    def run_batch(self, prompts, limits, cancelled, on_text, on_done):
        """Decode equal-length greedy requests. Callbacks are indexed by the request's row in `prompts`."""
        if not self.ad.OFFLOAD:
            raise ValueError(f"experimental batching: Raon-1 mini only, not {self.ad.NAME}")
        if self.gen is not None or self.two_stage_head:
            raise ValueError("experimental batching requires the standard head and no draft")
        size = len(prompts)
        if size < 2 or len(prompts[0]) < 3 or any(len(p) != len(prompts[0]) for p in prompts):
            raise ValueError("experimental batching requires at least two equal-length prompts")
        if len(limits) != size or any(limit < 1 for limit in limits):
            raise ValueError("experimental batching requires one positive token limit per row")
        # The previous single conversation can no longer be reused after a batched call.
        self.reset()
        cache = self.cache
        outputs = [[] for _ in prompts]
        shown = [""] * size
        active = [not cancelled(row) for row in range(size)]
        current = [p[-1] for p in prompts]
        greedy = self.G["_greedy_row"]
        finished = []
        batch = list(range(size))  # the request (original row) of each cache row
        shrink = True
        try:
            t = time.perf_counter()
            prefill_rows(self.model, [p[:-1] for p in prompts], cache, self.prefill_chunk)
            t_pre = time.perf_counter() - t
            start = time.perf_counter()
            while any(active):
                active = [running and not cancelled(row) for row, running in enumerate(active)]
                if not any(active):
                    break
                # Finished and cancelled rows leave the cache, so later steps compute only the live rows. If a cache
                # type cannot drop rows, they stay in the batch (computed, results ignored).
                keep = [i for i, row in enumerate(batch) if active[row]]
                if shrink and len(keep) < len(batch):
                    shrink = filter_batch_cache(cache, keep)
                    if shrink:
                        batch, current = [batch[i] for i in keep], [current[i] for i in keep]
                logits = self.off.decode_batch(self.model, mx.array([[y] for y in current]), cache)
                current = mx.stack([greedy(logits[i, -1]) for i in range(len(batch))]).tolist()
                for row, y in zip(batch, current):
                    if not active[row] or cancelled(row):
                        active[row] = False
                        continue
                    out = outputs[row]
                    eos = y in self.eos
                    if not eos:
                        out.append(y)
                    text = self.tok.decode(out)
                    done = eos or len(out) == limits[row]
                    if (done or not text.endswith("\ufffd")) and text.startswith(shown[row]):
                        if len(text) > len(shown[row]):
                            on_text(row, text[len(shown[row]):])
                        shown[row] = text
                    if done:
                        active[row] = False
                        duration = max(time.perf_counter() - start, 1e-9)
                        result = dict(text=text, finish_reason="stop" if eos else "length",
                                      prompt_tokens=len(prompts[row]), reused_tokens=0,
                                      prefilled_tokens=len(prompts[row]), completion_tokens=len(out),
                                      prefill_s=round(t_pre, 3), decode_tok_s=round(len(out) / duration, 1),
                                      batch_size=size)
                        finished.append((row, result))
                if any(active):
                    for row, result in finished:
                        on_done(row, result)
                    finished.clear()
        finally:
            try:
                self.off.finish()
            finally:
                self.reset()
                del cache
                mx.clear_cache()
        for row, result in finished:
            on_done(row, result)

    def _split_ids(self, text, start, mark):
        """Ids of text[start:], encoded in two pieces at `mark` when start <= mark < len(text). Returns (ids, number of
        ids before mark or None)."""
        if mark is not None and start <= mark < len(text):
            a = self.encode(text[start:mark])
            return a + self.encode(text[mark:]), len(a)
        return self.encode(text[start:]), None

    def _wants_snapshot(self, more):
        """A copy at the prompt's end is kept only for a model in memory whose cache could not be cut back by the next
        request: recurrent state, or a sliding window that wraps within the `more` tokens still to come this turn.
        Plain KV caches are cut back instead."""
        if self.ad.OFFLOAD:
            return False
        return any(c.offset + more >= c.max_size if isinstance(c, RotatingKVCache) else not c.is_trimmable()
                   for c in self.cache)

    def _reuse(self, text, mark):
        """The text does not extend the cached one (e.g. a chat template that renders an earlier answer differently
        from how it was generated). Keep the KV of the longest common token prefix when the cache can be cut back;
        otherwise go back to the copy kept at the end of the last chat prompt if the text starts with it; otherwise
        start over. Returns (ids still to feed, number of them before mark or None)."""
        ids, k = self._split_ids(text, 0, mark)
        snap, self.snap = self.snap, None
        n = 0
        if self.cache_ids and can_trim_prompt_cache(self.cache):
            lim = min(len(ids) - 1, len(self.cache_ids))
            while n < lim and ids[n] == self.cache_ids[n]:
                n += 1
        drop = len(self.cache_ids) - n
        if snap is not None and len(snap[1]) > n and text.startswith(snap[0]) and len(snap[0]) < len(text):
            self.cache, self.cache_ids = snap[2], snap[1]
            self.cache_text, self.cache_tokens = snap[0], len(snap[1])
            return self._split_ids(text, len(snap[0]), mark)
        if n == 0 or trim_prompt_cache(self.cache, drop) != drop:
            self.reset()
            return ids, k
        self.cache_ids = self.cache_ids[:n]
        self.cache_text, self.cache_tokens = "", n
        return ids[n:], (k - n if k is not None and k >= n else None)

    def _tokens(self, first, max_tokens, temperature, top_p, *, top_k=0):
        """The decode loop on the conversation's KV cache: yields token ids, starting by feeding `first`."""
        sampler = None if temperature <= 0 else make_sampler(
            temp=temperature, top_p=top_p if top_p < 1 else 0.0, top_k=top_k,
        )
        self._fed_ahead = None
        self._spec_rounds = None
        if self.spec is not None and sampler is None:
            yield from self._tokens_spec(first, max_tokens)
            return
        from adapters.attention_submit import ACTIVE

        ACTIVE[0] = self.ad.OFFLOAD
        try:
            if self._pipeline_ok():
                yield from self._tokens_pipelined(first, max_tokens, sampler)
                return
            y = first
            for _ in range(max_tokens):
                lg = self.model(mx.array([[y]]), cache=self.cache)[0, -1]
                if sampler is None:
                    y = self.ad.greedy(self.G, lg)
                else:
                    lp = lg.astype(mx.float32)
                    y = int(sampler((lp - mx.logsumexp(lp, axis=-1, keepdims=True))[None]).item())
                if self.off.plain_decode:
                    self.off.complete_plain_token()
                yield y
        finally:
            ACTIVE[0] = False

    def _pipeline_ok(self):
        """Gemma 4 and Qwen4 MoE: on unless RAON_PLAIN_PIPELINE=0, except Qwen4 MoE with its embedding tables on disk:
        a step's rows need its token on the CPU, so the step would wait for it anyway (measured: no gain). Raon-1 mini:
        opt-in (RAON_PLAIN_PIPELINE=1) for plain decoding without a draft, with the embedding on the GPU
        (RAON_GPU_EMBEDDING=1)."""
        if self.ad.OFFLOAD:
            return (os.environ.get("RAON_PLAIN_PIPELINE", "0") == "1" and self.gen is None and self.off.plain_decode
                    and getattr(getattr(self.model.model.embed_tokens, "_disk", None), "table", None) is not None)
        return os.environ.get("RAON_PLAIN_PIPELINE") != "0" and not self.disk_embedding

    def _tokens_spec(self, first, max_tokens):
        """Greedy decoding with the public draft (specdec.py): a round proposes up to block - 1 tokens after the
        newest one and verifies them with one call of all the rows; the target's own tokens are yielded up to and
        including the first one that differs from a proposal. After the consumer has taken what it wants of a round,
        the rows after the last yielded token leave the KV cache, the recurrent states, the expert cache's
        accounting and the draft's context, so the caches end as after the plain loop: every yielded token but the
        last is in the cache. When few proposals pass (specdec.Speculator.fallback_below), stretches of tokens are
        decoded one by one (_spec_plain), as Raon-1 mini's generator does."""
        sp, off = self.spec, self.off
        y, n = first, 0
        self._spec_rounds = self._spec_plain_n = 0
        ema, rounds, chunk = None, 0, specdec.FALLBACK_TOKENS
        while n < max_tokens:
            if rounds >= specdec.CHECK_ROUNDS and ema < sp.fallback_below:
                plain = self._spec_plain(y, min(chunk, max_tokens - n))
                try:
                    for y in plain:
                        n += 1
                        yield y
                finally:
                    plain.close()
                chunk = min(chunk * 2, specdec.FALLBACK_MAX)  # still low at the next check: decode plainly longer
                ema, rounds = None, 0
                continue
            if rounds >= specdec.CHECK_ROUNDS:
                chunk = specdec.FALLBACK_TOKENS
            k = min(sp.k, max_tokens - n - 1)
            if k:
                prop = sp.draft.propose(y, sp.draft.block - 1, sp.embed, sp.head)[:k]
                ids = mx.concatenate([mx.array([y]), prop.astype(mx.int32)])[None]
            else:
                ids = mx.array([[y]])
            states = self.ad.RecurrentRows(self.model, self.cache) if hasattr(self.ad, "RecurrentRows") else None
            off.verifying = True
            try:
                with sp.capture(), states or nullcontext():
                    tgt = mx.argmax(self.model(ids, cache=self.cache)[0], axis=-1)
            finally:
                off.verifying = False
            feats = sp.taps.take()
            mx.async_eval(tgt, feats)
            rows = ids[0].tolist()
            tgt = tgt.tolist()
            acc = 0
            while acc < k and rows[acc + 1] == tgt[acc]:
                acc += 1
            self._spec_rounds += 1
            rounds += 1
            ema = acc + 1 if ema is None else 0.7 * ema + 0.3 * (acc + 1)
            given = 0
            try:
                for t in tgt[:acc + 1]:
                    given += 1
                    n += 1
                    yield t
            finally:  # also when the consumer stops: keep the rows of the yielded tokens' inputs
                if given < len(rows):
                    specdec.keep_rows(self.cache, len(rows) - given)
                    if states is not None:
                        states.keep(given, rows[:given])
                    off.keep_rows(given)
                sp.draft.add_context(feats[:given])
            y = tgt[acc]

    def _spec_plain(self, y, count):
        """The draft's low-acceptance fallback: `count` plain one-row greedy steps from token y (the same calls as the
        plain loop), capturing the draft's taps; the draft reads them once at the end, also when the consumer stops
        early. Yields the tokens. With the plain pipeline (_pipeline_ok) a step is built and submitted from the previous
        step's pending token before the host reads it, as _tokens_pipelined does; a step fed ahead when the consumer
        stops is undone (step_marks), so the caches end as without the pipeline (RAON_SPEC_PIPELINE=0: off)."""
        sp, feats = self.spec, []
        if (os.environ.get("RAON_SPEC_PIPELINE") != "0" and count > 1 and self._pipeline_ok()
                and step_marks(self.cache) is not None):
            yield from self._spec_plain_pipelined(y, count)
            return
        try:
            for _ in range(count):
                with sp.capture():
                    lg = self.model(mx.array([[y]]), cache=self.cache)[0, -1]
                feats.append(sp.taps.take())
                mx.async_eval(lg, feats[-1])
                y = self.ad.greedy(self.G, lg)
                self._spec_plain_n += 1
                yield y
        finally:
            if feats:
                sp.draft.add_context(mx.concatenate(feats, axis=0))

    def _spec_plain_pipelined(self, y, count):
        sp, off, feats = self.spec, self.off, []
        off.plain_pipeline = off.defer_slot_write_fence = True
        ahead, marks = False, None

        def step(tok):
            with sp.capture():
                lg = self.model(tok.reshape(1, 1), cache=self.cache)[0, -1]
            nxt = self.ad.next_token(self.G, lg)
            feats.append(sp.taps.take())
            mx.async_eval(nxt, feats[-1])
            return nxt

        try:
            nxt = step(mx.array([y], dtype=mx.uint32))
            for i in range(count):
                cur = nxt
                ahead = i + 1 < count
                if ahead:
                    marks = step_marks(self.cache)
                    nxt = step(cur)  # feeds token i (still pending) and starts token i + 1
                y = int(cur.item())
                self._spec_plain_n += 1
                yield y
            ahead = False
        except GeneratorExit:
            if ahead and marks is not None:
                mx.eval(nxt)
                undo_step(marks)
                feats.pop()  # the undone step's taps: the draft has not seen that position
                off.drop_token()
            raise
        finally:
            off.plain_pipeline = False
            off.defer_slot_write_fence = type(off).defer_slot_write_fence
            if feats:
                sp.draft.add_context(mx.concatenate(feats, axis=0))

    def _tokens_pipelined(self, first, max_tokens, sampler):
        """Same tokens as the plain loop, one step ahead: token t+1 is built and submitted from token t's pending id
        before the host reads token t, so Python, the embedding and the next token's first layers no longer leave the
        GPU idle at the token boundary. The expert cache fence waits on the last MoE output instead of the sample.
        When the caller stops early (end of sequence, stop string), the step fed ahead is in the cache already. It is
        undone (step_marks), so the KV cache, the recurrent state and the expert cache end as after the plain loop,
        which feeds that token with the end of turn as a prompt call; only the random state has drawn one more sample.
        A cache that cannot be undone keeps it (_decode feeds the rest of the tail)."""
        off = self.off
        off.plain_pipeline = off.defer_slot_write_fence = True
        marks = None

        def step(y):
            lg = self.model(y.reshape(1, 1), cache=self.cache)[0, -1]
            if sampler is None:
                nxt = self.ad.next_token(self.G, lg)
            else:
                lp = lg.astype(mx.float32)
                nxt = sampler((lp - mx.logsumexp(lp, axis=-1, keepdims=True))[None])
            mx.async_eval(nxt)
            return nxt

        try:
            nxt = step(mx.array([first], dtype=mx.uint32))
            for i in range(max_tokens):
                cur = nxt
                ahead = i + 1 < max_tokens
                if ahead:
                    marks = None if self.ad.OFFLOAD else step_marks(self.cache)  # Raon-1 mini: dropped from the tail
                    nxt = step(cur)  # feeds token t (still pending) and starts token t+1
                y = int(cur.item())
                # already in the cache when the consumer stops here (unless it is undone below)
                self._fed_ahead = y if ahead and marks is None else None
                yield y
        except GeneratorExit:
            if ahead and marks is not None:
                mx.eval(nxt)  # the step is done, its expert slot reads too
                undo_step(marks)
                off.drop_token()
            raise
        finally:
            off.plain_pipeline = False
            off.defer_slot_write_fence = type(off).defer_slot_write_fence

    def _collect(self, tokens, stop, on_text):
        """Consume generated ids up to an end-of-sequence token or a stop string, streaming text to on_text.
        Returns (ids without the end token, finish_reason, cut position or None, full text, answer).
        The text grows by each token's piece (a byte-level tokenizer's stream decoder) instead of decoding every id
        again at every token; other tokenizers decode the whole output each time. Only the end of the text that could
        still become a stop string is held back."""
        out, finish, shown, cut, s = [], "length", "", None, ""
        step = incremental_decoder(self.tok) if stop or on_text else None
        longest = max((len(x) for x in stop), default=0)
        for y in tokens:
            if self._t_first is None:
                self._t_first = time.perf_counter()
            if y in self.eos:
                finish = "stop"
                break
            out.append(y)
            if not (stop or on_text):
                continue
            before = len(s)
            if step is not None:
                try:
                    piece = step(y)
                except Exception:  # e.g. an id the stream decoder does not take: decode everything from here on
                    step, before = None, 0
                else:
                    s += piece or ""  # None: the token ends inside a character
            if step is None:
                s, before = self.tok.decode(out), 0
            start = max(0, before - longest + 1)
            hit = min((i for i in (s.find(x, start) for x in stop) if i >= 0), default=-1)
            if hit >= 0:
                cut, finish = hit, "stop"
            if on_text:
                ready = s[:hit] if hit >= 0 else s[:len(s) - held(s, stop)]
                if not ready.endswith("\ufffd") and len(ready) > len(shown) and ready.startswith(shown):
                    on_text(ready[len(shown):])
                    shown = ready
            if cut is not None:
                break
        full = self.tok.decode(out)
        answer = full if cut is None else full[:cut]
        if on_text and len(answer) > len(shown) and answer.startswith(shown):
            on_text(answer[len(shown):])
        return out, finish, cut, full, answer

    def _decode(self, text, chat, new, n_reused, t_pre, max_tokens, temperature, top_p, stop, on_text, *, top_k=0):
        self.off.reset_stats()
        head = (adapter.head_request(self.G, self.model, adapter.sampling(self.G, temperature, top_p, top_k=top_k))
                if self.two_stage_head else nullcontext())
        t = time.perf_counter()
        tokens = self._tokens(new[-1], max_tokens, temperature, top_p, top_k=top_k)
        try:
            with head:
                out, finish, cut, full, answer = self._collect(tokens, stop, on_text)
        finally:
            tokens.close()  # a pipelined loop settles the step it fed ahead
        t_end = time.perf_counter()
        dt = t_end - t
        # A chosen token is fed on the next step, so the last one is not in the cache yet unless the answer ended with
        # the end-of-sequence token. A chat turn is closed as the template renders an earlier answer.
        tail = out[-1:] if (out and finish != "stop") or cut is not None else []
        tail = tail + (self.end_ids if chat else [])
        stale = False
        if self._fed_ahead is not None:  # pipelined loop: the last yielded token is already in the cache
            if tail[:1] == [self._fed_ahead]:
                tail = tail[1:]
            else:
                stale = True  # e.g. end of sequence outside a chat: the next request rebuilds the cache
            self._fed_ahead = None
        if tail:
            spec = self.spec if self._spec_rounds is not None else None  # the draft has read up to here
            with spec.capture() if spec else nullcontext():
                mx.eval(self.model(mx.array([tail]), cache=self.cache))
            if spec:
                mx.eval(spec.feed())
        self.off.finish()
        self.cache_text = text + full + (self.end_of_turn if chat else "")
        self.cache_ids = self.cache_ids[:n_reused] + new + out + (self.end_ids if chat else [])
        self.cache_tokens = len(self.cache_ids)
        if stale:
            self.cache_text, self.cache_ids = "", []
        st = self.off.stats()
        res = dict(text=answer, finish_reason=finish, prompt_tokens=n_reused + len(new),
                   reused_tokens=n_reused, prefilled_tokens=len(new), completion_tokens=len(out),
                   prefill_s=round(t_pre, 3), decode_tok_s=round(len(out) / max(dt, 1e-9), 1),
                   **self._times(t_end),
                   hit_rate=round(st["hit_rate"], 3), disk_reads_per_token=round(st["n_read"] / max(len(out), 1), 1),
                   skipped_per_token=round(st["dropped"] / max(len(out), 1), 1),
                   peak_gb=round(mx.get_peak_memory() / 1e9, 2))
        if self._spec_rounds is not None:  # tokens per verify call (with the end-of-sequence token, if any)
            res["draft_rounds"], res["draft_plain_tokens"] = self._spec_rounds, self._spec_plain_n  # fallback tokens
            res["accepted_length"] = round((len(out) + (finish == "stop" and cut is None) - self._spec_plain_n)
                                           / max(self._spec_rounds, 1), 2)
        return res

    def _times(self, t_end):
        """ttft_s: from the start of run() to the first generated token (encoding the text, prefill, the
        first step); decode_s: from the first token to the end of decoding (the next tokens' steps)."""
        t_first = self._t_first if self._t_first is not None else t_end
        return dict(ttft_s=round(t_first - self._t_req, 4), decode_s=round(t_end - t_first, 4))

    def _run_draft(self, text, max_tokens, temperature, top_p, stop, on_text, *, top_k=0, seed=None):
        """Speculative decoding with the DFlash2 draft. The engine keeps the generator's cache and a copy of it at the
        end of the last prompt (adapters/draft_resume.py): when the text starts with that prompt, the cache goes back
        there and only the rest (the earlier answer, the new message) is processed; otherwise the whole prompt is (and
        always with RAON_DRAFT_REUSE=0 or the opt-in draft options)."""
        from adapters.draft_resume import resumed

        st, self.draft_state = self.draft_state, None
        mark = self.prompt_mark
        if st is not None and mark is not None and len(text) > len(st[0]) and text.startswith(st[0]):
            prev_text, prev_ids, cache, snap, draft_state = st
            self.gen._restore(cache, snap)
            self.gen.draft.set_state(draft_state)
            ids, start = prev_ids + self.encode(text[len(prev_text):]), len(prev_ids)
        else:
            ids, start = self.encode(text), 0
            self.reset()
            cache = self.model.make_cache()
        del st
        self.off.reset_stats()
        sampling = adapter.sampling(self.G, temperature, top_p, top_k=top_k, seed=seed)  # no seed: a random key
        t0 = time.perf_counter()
        first = []
        if mark is not None:
            mark.armed, mark.mark = True, None

        def stream():
            with resumed(self.gen, cache, start):
                for y in self.gen.stream(ids, max_tokens, eos=self.eos, sampling=sampling, effort=self.effort):
                    if not first:
                        first.append(time.perf_counter())
                    yield int(y)
        tokens = stream()
        try:
            out, finish, cut, full, answer = self._collect(tokens, stop, on_text)
        finally:
            tokens.close()
            if mark is not None:
                mark.armed = False
        t1 = time.perf_counter()
        self.off.finish()
        if mark is not None and mark.mark is not None:
            self.draft_state = (text, ids, cache) + mark.mark
            mark.mark = None
        t_first = first[0] if first else t1
        st = self.off.stats()
        return dict(text=answer, finish_reason=finish, prompt_tokens=len(ids), reused_tokens=start,
                    prefilled_tokens=len(ids) - start, completion_tokens=len(out),
                    prefill_s=round(t_first - t0, 3),  # prompt and first token
                    decode_tok_s=round(max(len(out) - 1, 0) / max(t1 - t_first, 1e-9), 1),
                    **self._times(t1),
                    hit_rate=round(st["hit_rate"], 3), disk_reads_per_token=round(st["n_read"] / max(len(out), 1), 1),
                    skipped_per_token=round(st["dropped"] / max(len(out), 1), 1),
                    peak_gb=round(mx.get_peak_memory() / 1e9, 2))
