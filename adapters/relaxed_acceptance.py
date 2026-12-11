"""Opt-in, changes the output distribution (less exact, faster): with the DFlash2 draft and a sampled request, a
proposed token whose probability under the target's filtered distribution (temperature, top-k, top-p) is at least
tau is accepted, as well as the ones standard speculative sampling accepts (u < p). A rejected row draws from the
target's distribution without the proposed token, as standard speculative sampling does; a fully accepted block draws
the next token from the last row. So a token the target gives p >= tau comes out with certainty when the draft
proposes it, instead of with probability p. Greedy requests are unchanged.
Estimated from a recorded 467 rounds (3 coding prompts): tau 0.2 gives +0.29 tokens per verify (about +9.5 %); the
newly accepted tokens were the target's first (61 %) or second (36 %) choice."""
import mlx.core as mx


def use_relaxed_acceptance(generator, package, tau):
    if not 0 < tau <= 1:
        raise ValueError("relaxed acceptance: tau must be in (0, 1]")
    candidates = package["_candidates"]

    def accept_relaxed(logits, prop, toks, feats, sp, key, pos, ema, rounds):
        n_p = len(prop)
        key, k1, k2 = mx.random.split(key, 3)
        u = mx.random.uniform(shape=(n_p,), key=k1)
        ids_c, p = candidates(logits[:n_p + 1].astype(mx.float32), sp)
        prop_a = mx.array(prop)
        if ids_c is None:
            px = p[mx.arange(n_p), prop_a]
            hit = mx.arange(p.shape[-1])[None] == prop_a[:, None]
        else:
            hit = ids_c[:n_p] == prop_a[:, None]
            px = mx.sum(mx.where(hit, p[:n_p], 0.0), axis=-1)
        w = mx.concatenate([mx.where(hit, 0.0, p[:n_p]), p[n_p:n_p + 1]], axis=0)  # rejected row: p without x
        j = mx.random.categorical(mx.log(w), key=k2)
        ctok = j if ids_c is None else mx.take_along_axis(ids_c, j[:, None], axis=-1)[:, 0]
        accept = (u < px) | (px >= tau)
        mx.eval(accept, ctok)
        accept, ctok = accept.tolist(), ctok.tolist()
        acc = 0
        while acc < n_p and accept[acc]:
            acc += 1
        return acc, ctok[acc], None, key

    generator._accept_sampling = accept_relaxed
