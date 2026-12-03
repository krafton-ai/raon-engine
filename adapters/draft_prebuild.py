"""Prepare the next draft only after the current proposal has been accepted."""
import mlx.core as mx


def use_accepted_draft_prebuild(generator):
    """Keep serial target verification and reuse the accepted draft graph."""
    if not all(hasattr(generator, method) for method in ("_prebuild", "_propose_and_verify", "_cut", "_block_for")):
        return

    def propose_and_verify(cache, bonus, position, ema, prebuilt):
        draft = generator.draft
        block = generator._block_for(ema)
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

    def prepare(accept):
        def accept_and_prepare(logits, proposal, tokens, features, *args):
            accepted, token, prebuilt, *tail = accept(logits, proposal, tokens, features, *args)
            if accepted == len(proposal):
                position, ema, rounds = args[-3:]
                prebuilt = generator._prebuild(features, token, len(tokens), position, ema, rounds)
            return accepted, token, prebuilt, *tail

        return accept_and_prepare

    generator._propose_and_verify = propose_and_verify
    generator._accept_greedy = prepare(generator._accept_greedy)
    generator._accept_sampling = prepare(generator._accept_sampling)
