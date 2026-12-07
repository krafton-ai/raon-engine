"""Prepare the next draft only after the current proposal has been accepted."""
import mlx.core as mx


def use_accepted_draft_prebuild(generator, *, prepare_partial=False, greedy_scores_only=False):
    """Keep serial target verification and reuse the accepted draft graph."""
    if not all(hasattr(generator, method) for method in ("_prebuild", "_propose_and_verify", "_cut", "_block_for")):
        return

    def propose_and_verify(cache, bonus, position, ema, prebuilt):
        draft = generator.draft
        block = generator._block_for(ema)
        if prebuilt is not None and prebuilt[1] is None:
            # An accepted prefix already updated the draft context.
            draft.set_state(prebuilt[-1])
            prebuilt = None
        if prebuilt is None or prebuilt[1] != block:
            proposal = generator._propose(bonus, position, ema)
        else:
            _, _, scores, candidates, _, state = prebuilt
            draft.set_state(state)
            draft.block = block
            mx.eval(scores, candidates)
            proposal = generator._cut(draft.select(scores, candidates))
        tokens = [bonus, *proposal]
        return (proposal, tokens) + generator._verify(cache, tokens)

    def prepare_scores(features, token, kept, position, ema, rounds):
        next_ema = kept if ema is None else 0.7 * ema + 0.3 * kept
        if rounds + 1 >= generator.check_rounds and next_ema < generator.fallback_below:
            return None
        draft = generator.draft
        prior_state, prior_block = draft.state(), draft.block
        try:
            draft.add_context(features[:kept])
            draft.block = generator._block_for(next_ema)
            # The host selector only needs the full score and candidate tables.
            scores, candidates, _ = draft.propose_graph(generator.model, token, position + kept)
            return kept, draft.block, scores, candidates, None, draft.state()
        finally:
            draft.set_state(prior_state)
            draft.block = prior_block

    def prepare(accept, prebuild):
        def accept_and_prepare(logits, proposal, tokens, features, *args):
            accepted, token, prebuilt, *tail = accept(logits, proposal, tokens, features, *args)
            position, ema, rounds = args[-3:]
            if accepted == len(proposal):
                prebuilt = prebuild(features, token, len(tokens), position, ema, rounds)
            elif prepare_partial and prebuilt is None:
                kept = accepted + 1
                next_ema = kept if ema is None else 0.7 * ema + 0.3 * kept
                if rounds + 1 < generator.check_rounds or next_ema >= generator.fallback_below:
                    draft = generator.draft
                    prior = draft.state()
                    try:
                        draft.add_context(features[:kept])
                        context = draft.state()
                        mx.async_eval(context[0], context[1])
                    finally:
                        draft.set_state(prior)
                    prebuilt = (kept, None, None, None, None, context)
            return accepted, token, prebuilt, *tail

        return accept_and_prepare

    generator._propose_and_verify = propose_and_verify
    prebuild = generator._prebuild
    generator._accept_greedy = prepare(generator._accept_greedy, prepare_scores if greedy_scores_only else prebuild)
    generator._accept_sampling = prepare(generator._accept_sampling, prebuild)
