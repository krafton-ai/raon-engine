"""Queue expert reads after the last GPU use of a layer's current slots."""
from concurrent.futures import ThreadPoolExecutor
from functools import wraps

import mlx.core as mx
import numpy as np


class RetiredSlotReads:
    def __init__(self, offload):
        self.offload = offload
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.scheduled = {}
        self.boundary = {}

    def submit(self, readers, selected):
        arrays = tuple(ids for _, ids in selected)
        # Submit to Metal from the calling thread. The worker only waits on
        # this layer group's submitted readers before reusing its slots.
        mx.async_eval(readers, arrays)
        task = self.worker.submit(self._after_readers, readers, selected)
        self.scheduled.update((layer, task) for layer, _ in selected)

    def _after_readers(self, readers, selected):
        mx.eval(readers, [ids for _, ids in selected])
        for layer, ids in selected:
            bank = self.offload.caches[layer]
            bank.publish()
            bank.account(np.asarray(ids).reshape(-1).tolist())

    def consume(self, layer):
        task = self.boundary.pop(layer, None)
        if task is None:
            return False
        task.result()
        return True

    def close(self):
        self.worker.shutdown(wait=True)


def use_retired_slot_reads(generator, offload):
    stream = generator._stream

    @wraps(stream)
    def run(ids, max_tokens, eos, sampling, effort=None):
        offload.enable_retired_slot_reads = len(ids) > generator.draft.window and (
            sampling is None or sampling.greedy
        )
        try:
            yield from stream(ids, max_tokens, eos, sampling, effort)
        finally:
            offload.enable_retired_slot_reads = False

    generator._stream = run
