"""Read the DFlash2 score rows used to select the proposed chain."""
import math

import mlx.core as mx
import numpy as np


def use_host_selector(draft):
    """Read the score table as a view and convert only the rows visited by the chain."""
    original = draft.select

    def select(scores, candidates):
        steps, width = draft.block - 1, draft.top_k
        if (scores.dtype != mx.float32 or not 1 <= steps <= 7 or width != 16
                or scores.shape != (steps, width, width) or candidates.shape != (steps, width)):
            return original(scores, candidates)
        table = np.asarray(scores)
        ids = np.asarray(candidates)
        previous = 0
        tokens, confidence = [], []
        for step in range(steps):
            row = table[step, previous].tolist()
            previous = max(range(width), key=row.__getitem__)
            peak = row[previous]
            tokens.append(int(ids[step, previous]))
            confidence.append(1.0 / sum(math.exp(value - peak) for value in row))
        draft.last_conf = confidence
        return tokens

    draft.select = select
