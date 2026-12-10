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
    def run_batch(self, rows, limits, cancel_on_text=False):
        target = engine.Engine.__new__(engine.Engine)
        target.ad = SimpleNamespace(OFFLOAD=True, NAME="Raon-1 mini")
        target.gen = None
        target.two_stage_head = False
        target.prefill_chunk = 512
        target.model = Mock()
        target.cache = Mock()
        target.off = Mock()
        target.off.decode_batch.side_effect = [np.array(row).reshape(len(limits), 1) for row in rows]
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
        with patch.object(engine, "mx", fake_mx), patch.object(engine, "prefill_rows"):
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


if __name__ == "__main__":
    unittest.main()
