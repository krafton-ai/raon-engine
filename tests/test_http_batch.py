import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import engine
import server


class WorkerTests(unittest.TestCase):
    def start(self, flag, requests, cap=8):
        worker = server.Worker(SimpleNamespace(experimental_batch=flag, decode_concurrency=cap))
        fake = Mock(effort=None, default_effort=None, cache_text="")
        fake.encode.side_effect = lambda text: list(range(len(text)))
        fake.complete.return_value = {"text": "single"}
        fake.run_batch.side_effect = (
            lambda prompts, limits, cancelled, on_text, on_done:
            [on_done(row, {"text": str(row), "batch_size": len(prompts)}) for row in range(len(prompts))]
        )
        outputs = []
        for text, options in requests:
            options = {"temperature": 0, "stop": [], "max_tokens": 5, **options}
            outputs.append(worker.submit(False, text, options)[0])
        with patch.object(server, "engine_from", return_value=fake):
            worker.start()
            self.assertTrue(worker.ready.wait(timeout=2))
        return [q.get(timeout=2) for q in outputs], fake

    def test_default_is_sequential(self):
        outputs, fake = self.start(False, [("abc", {}), ("def", {})])
        self.assertEqual([data["text"] for _, data in outputs], ["single", "single"])
        fake.run_batch.assert_not_called()

    def test_concurrency_one_uses_single_path(self):
        outputs, fake = self.start(True, [("abc", {}), ("def", {})], cap=1)
        self.assertEqual([data["text"] for _, data in outputs], ["single", "single"])
        fake.run_batch.assert_not_called()
        fake.encode.assert_not_called()

    def test_equal_length_requests_batch(self):
        outputs, fake = self.start(True, [("abc", {}), ("def", {"max_tokens": 8})])
        self.assertEqual(outputs, [("done", {"text": "0", "batch_size": 2}),
                                   ("done", {"text": "1", "batch_size": 2})])
        self.assertEqual(fake.run_batch.call_args.args[1], [5, 8])
        fake.complete.assert_not_called()

    def test_admits_larger_groups_up_to_cap(self):
        outputs, fake = self.start(True, [(str(i) * 3, {}) for i in range(5)], cap=3)
        self.assertEqual([data["batch_size"] for _, data in outputs], [3, 3, 3, 2, 2])
        self.assertEqual([len(call.args[0]) for call in fake.run_batch.call_args_list], [3, 2])

    def test_incompatible_requests_fall_back_in_order(self):
        for requests in ([("abc", {}), ("defg", {})], [("abc", {}), ("def", {"stop": ["x"]})],
                         [("abc", {}), ("def", {"temperature": 0.4})]):
            with self.subTest(requests=requests):
                outputs, fake = self.start(True, requests)
                self.assertEqual([data["text"] for _, data in outputs], ["single", "single"])
                self.assertEqual([call.args[0] for call in fake.complete.call_args_list],
                                 [text for text, _ in requests])
                fake.run_batch.assert_not_called()


class BatchCLIOptionsTests(unittest.TestCase):
    def test_concurrency_aliases(self):
        for option in ("--decode-concurrency", "--max-num-seqs", "--max-batch-size"):
            with self.subTest(option=option), patch.object(sys, "argv", ["server.py", "--model", "KRAFTON/Raon-1-mini-mlx", option, "4"]):
                with patch.object(server, "Worker", side_effect=RuntimeError("after parsing")) as worker:
                    with self.assertRaisesRegex(RuntimeError, "after parsing"):
                        server.main()
                args = worker.call_args.args[0]
                self.assertEqual(args.decode_concurrency, 4)
                self.assertFalse(args.experimental_batch)


class EngineBatchTests(unittest.TestCase):
    def run_batch(self, rows, limits, cancel_on_text=False, can_filter=True):
        """rows: each step's token for every original row. The fake model returns the tokens of the rows still in
        the batch; self.widths records how many rows each step received."""
        target = engine.Engine.__new__(engine.Engine)
        target.ad = SimpleNamespace(OFFLOAD=True, NAME="Raon-1 mini")
        target.gen = None
        target.two_stage_head = False
        target.prefill_chunk = 512
        target.model = Mock()
        target.cache = Mock()
        target.off = Mock()
        live, self.widths = list(range(len(limits))), []

        def decode_batch(model, inputs, cache):
            self.widths.append(inputs.shape[0])
            return np.array([rows[len(self.widths) - 1][r] for r in live]).reshape(len(live), 1)

        def filter_cache(cache, keep):
            self.assertIs(cache, target.cache)
            if can_filter:
                live[:] = [live[i] for i in keep]
            return can_filter

        target.off.decode_batch.side_effect = decode_batch
        target.G = {"_greedy_row": lambda value: value}
        target.eos = {0}
        target.tok = SimpleNamespace(decode=lambda tokens: "".join(chr(token) for token in tokens))
        target.reset = Mock()
        pieces, completed, cancelled = [[] for _ in limits], {}, set()

        def on_text(row, piece):
            pieces[row].append(piece)
            if cancel_on_text and row == 0:
                cancelled.add(row)

        fake_mx = SimpleNamespace(array=np.array, stack=np.stack, reset_peak_memory=lambda: None,
                                  clear_cache=lambda: None)
        with patch.object(engine, "mx", fake_mx), patch.object(engine, "prefill_rows"), \
                patch.object(engine, "filter_batch_cache", side_effect=filter_cache):
            target.run_batch([[1, 2, 3]] * len(limits), limits, cancelled.__contains__,
                              on_text, completed.__setitem__)
        self.assertEqual(target.off.decode_batch.call_count, len(rows))
        target.off.finish.assert_called_once()
        self.assertEqual(target.reset.call_count, 2)
        return pieces, completed

    def test_other_families_are_rejected(self):
        target = engine.Engine.__new__(engine.Engine)
        target.ad = SimpleNamespace(OFFLOAD=False, NAME="Gemma 4")
        with self.assertRaisesRegex(ValueError, "Raon-1 mini only"):
            target.run_batch([[1, 2, 3]] * 2, [1, 1], lambda row: False, None, None)

    def test_eos_and_limit_are_independent(self):
        pieces, complete = self.run_batch([(65, 97), (0, 98), (67, 99)], (5, 3))
        self.assertEqual(pieces, [["A"], ["a", "b", "c"]])
        self.assertEqual(complete[0]["completion_tokens"], 1)
        self.assertEqual(complete[0]["finish_reason"], "stop")
        self.assertEqual(complete[1]["text"], "abc")
        self.assertEqual(complete[1]["finish_reason"], "length")

    def test_eight_rows_have_independent_results(self):
        first = list(range(65, 73))
        pieces, complete = self.run_batch([first], [1] * len(first))
        self.assertEqual(pieces, [[chr(y)] for y in first])
        self.assertEqual([r["batch_size"] for r in complete.values()], [8] * len(first))

    def test_cancelled_row_stops_emitting(self):
        pieces, complete = self.run_batch([(65, 97), (66, 98)], (5, 2), cancel_on_text=True)
        self.assertEqual(pieces, [["A"], ["a", "b"]])
        self.assertEqual(list(complete), [1])
        self.assertEqual(self.widths, [2, 1])  # the cancelled row leaves before the next step

    def test_finished_rows_leave_the_batch(self):
        # Row 1 ends by EOS at step 2, row 0 by its limit at step 3; row 2 continues alone.
        steps = [(65, 97, 120), (66, 0, 121), (67, 98, 122), (68, 99, 123)]
        pieces, complete = self.run_batch(steps, (3, 5, 4))
        self.assertEqual(self.widths, [3, 3, 2, 1])
        self.assertEqual(pieces, [["A", "B", "C"], ["a"], ["x", "y", "z", "{"]])
        self.assertEqual({row: r["text"] for row, r in complete.items()}, {0: "ABC", 1: "a", 2: "xyz{"})
        self.assertEqual([complete[row]["finish_reason"] for row in range(3)], ["length", "stop", "length"])
        self.assertEqual([complete[row]["batch_size"] for row in range(3)], [3, 3, 3])

    def test_rows_stay_when_the_cache_cannot_drop_them(self):
        steps = [(65, 97, 120), (66, 0, 121), (67, 98, 122), (68, 99, 123)]
        pieces, complete = self.run_batch(steps, (3, 5, 4), can_filter=False)
        self.assertEqual(self.widths, [3, 3, 3, 3])
        self.assertEqual({row: r["text"] for row, r in complete.items()}, {0: "ABC", 1: "a", 2: "xyz{"})


class FilterBatchCacheTests(unittest.TestCase):
    """CPU-only: small caches with the layouts of Raon-1 mini's make_cache() after a batched prompt."""
    PACKAGE = ("/Users/waitlee/.cache/huggingface/hub/models--KRAFTON--Raon-1-mini-mlx/snapshots/"
               "f4b4a36ab4e72fa29fdad69e08bd27309bf52fcf/raon_mlx_model.py")

    def setUp(self):
        import mlx.core as mx
        self.mx = mx
        self.device = mx.default_device()
        mx.set_default_device(mx.cpu)

    def tearDown(self):
        self.mx.set_default_device(self.device)

    def effort_cache_class(self):
        import importlib.util
        if not os.path.exists(self.PACKAGE):
            self.skipTest("Raon-1 mini package not downloaded")
        spec = importlib.util.spec_from_file_location("raon_mlx_model_filter_test", self.PACKAGE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # class definitions only; no weights
        return module.EffortCache

    def caches(self, rows, alpha=(0.5,)):
        from mlx_lm.models.cache import ArraysCache, KVCache
        mx = self.mx
        per_row = mx.arange(rows, dtype=mx.float32)
        mla = KVCache()
        mla.step = 8
        mla.update_and_fetch(mx.broadcast_to(per_row.reshape(rows, 1, 1, 1), (rows, 1, 5, 4)),
                             mx.broadcast_to(per_row.reshape(rows, 1, 1, 1), (rows, 1, 5, 2)))
        rda = ArraysCache(2)
        rda[0] = mx.broadcast_to(per_row.reshape(rows, 1, 1), (rows, 3, 6))
        rda[1] = mx.broadcast_to(per_row.reshape(rows, 1, 1, 1), (rows, 2, 4, 4))
        effort = self.effort_cache_class()(2)
        effort[0], effort[1] = rda[0] + 100, rda[1] + 100
        effort.alpha, effort.active = mx.array(alpha, dtype=mx.float32), True
        return [rda, effort, mla]

    def test_keeps_selected_rows_of_every_cache(self):
        rda, effort, mla = cache = self.caches(4)
        self.assertTrue(engine.filter_batch_cache(cache, [1, 3]))
        self.assertEqual(mla.offset, 5)
        self.assertEqual(mla.keys.shape, (2, 1, 8, 4))
        self.assertEqual(mla.keys[:, 0, 0, 0].tolist(), [1, 3])
        self.assertEqual(mla.values[:, 0, :5, 0].tolist(), [[1] * 5, [3] * 5])
        self.assertEqual([rda[0][:, 0, 0].tolist(), rda[1][:, 0, 0, 0].tolist()], [[1, 3], [1, 3]])
        self.assertEqual([effort[0][:, 0, 0].tolist(), effort[1][:, 0, 0, 0].tolist()], [[101, 103], [101, 103]])
        self.assertEqual(effort.alpha.tolist(), [0.5])  # one alpha for the whole batch stays
        self.assertTrue(engine.filter_batch_cache(cache, [1]))
        self.assertEqual(mla.keys[:, 0, 0, 0].tolist(), [3])
        self.assertEqual(effort[1].shape, (1, 2, 4, 4))
        self.assertEqual(effort.alpha.tolist(), [0.5])

    def test_per_row_alpha_is_filtered(self):
        _, effort, _ = cache = self.caches(3, alpha=(0.1, 0.2, 0.3))
        self.assertTrue(engine.filter_batch_cache(cache, [0, 2]))
        self.assertEqual([round(a, 3) for a in effort.alpha.tolist()], [0.1, 0.3])

    def test_unknown_layout_changes_nothing(self):
        from mlx_lm.models.cache import RotatingKVCache
        for broken in ("alpha", "type", "rows"):
            with self.subTest(broken=broken):
                rda, effort, mla = cache = self.caches(4)
                if broken == "alpha":
                    effort.alpha = self.mx.zeros((2,))
                elif broken == "type":
                    cache.append(RotatingKVCache(max_size=4))
                else:
                    rda[1] = rda[1][:3]
                keys = mla.keys
                self.assertFalse(engine.filter_batch_cache(cache, [0]))
                self.assertIs(mla.keys, keys)
                self.assertEqual(effort[0].shape[0], 4)


if __name__ == "__main__":
    unittest.main()
