"""Synthetic tests only. No GPU, network, checkpoint, annotations, or video needed."""
import contextlib
import io
import itertools
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import protocol
from protocol import METHODS, TASKS, Run, save
from report import report, scores, timings, paired
from stream import replay, sample


def question(i, t, task="OCR"):
    return dict(id=str(i), time=t, text="What?", task=task, options=["a", "b", "c", "d", "e"], answer="E")


class Frame:
    def __init__(self, i):
        self.i = i

    def to_image(self):
        return self

    def convert(self, mode):
        return self.i


class Fake:
    def reset(self, video):
        self.seen = []
        self.writes = []
        self.calls = []
        self.kv_s = .5
        self.compression_s = None

    def write(self, frames):
        self.writes.append(list(frames))
        self.seen.extend(frames)

    def answer(self, q):
        assert set(q) == {"text", "options", "id"}
        self.calls.append(len(self.seen))
        return "E"

    def read_stats(self):
        return {}


def simulate(qs):
    fake = Fake()
    frames = [(float(i), Frame(i)) for i in range(40)]
    out = replay(fake, frames, qs, itertools.count().__next__, "video")
    return fake, out


class ProtocolTests(unittest.TestCase):
    def test_pts_sampling(self):
        decoded = [(x, None) for x in (0., .35, .52, .54, 1.01, 2.1)]
        self.assertEqual([t for t, _ in sample(decoded, 2)], [0., .52, 1.01, 2.1])
        self.assertEqual([t for t, _ in sample(decoded, .5)], [0., 2.1])

    def test_prefixes_and_chunk_boundary(self):
        qs = [question(i, t) for i, t in enumerate([0, 1.9, 1.9, 15, 16, 16.5, 45])]
        fake, row = simulate(qs)
        self.assertEqual(fake.calls, [1, 2, 2, 16, 17, 17, 40])
        self.assertEqual(list(map(len, fake.writes)), [1, 1, 14, 1, 15, 8])
        self.assertEqual(fake.seen, list(range(40)))
        self.assertEqual(row["questions"][1]["prefix"], row["questions"][2]["prefix"])
        self.assertIsNone(timings([row | {"peak_bytes": 1, "gpu": "mock"}])["compression_ms_per_frame"])

    def test_no_future_frame(self):
        with self.assertRaises(ValueError):
            replay(Fake(), [(1, Frame(1))], [question(1, .3)], itertools.count().__next__, "video")
        self.assertEqual(simulate([question(0, 1)])[0].seen, [0, 1])

    def test_macro_not_micro(self):
        qs = [dict(task=t, prediction="A", answer="A") for t in TASKS["RT"]]
        qs.extend(dict(task=t, prediction="B", answer="A") for t in TASKS["BT"])
        s = scores(qs)
        self.assertEqual((s["RT"], s["BT"], s["RT_BT"]), (100, 0, 50))
        self.assertAlmostEqual(s["micro_pct"], 200/3)
        self.assertIsNone(scores(qs[:3])["RT_BT"])
        rows = {m: [dict(questions=qs)] for m in METHODS}
        self.assertEqual(paired(rows, METHODS, 20)["mukv-rekv"]["RT_BT"], [0, 0])
        rows["ours_recent3"] = [dict(questions=[dict(q, prediction="A") for q in qs])]
        self.assertEqual(paired(rows, protocol.OURS, 20)["ours_recent3-ours"]["RT_BT"], [50, 50])

    def test_verify_and_refuse_mixed_results(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(protocol, "ASSETS", Path(folder)), \
                patch.object(protocol, "roster", return_value={"video": [question(1, 1)]}):
            run = Run("test", 2, 1)
            run.initialize(create=True)
            for method in METHODS:
                row = simulate(run.items["video"])[1]
                row.update(video="video", method=method, run=run.identity, peak_bytes=12, gpu="mock")
                if method != "rekv":
                    row.update(compression_s=.2)
                if method in protocol.OURS:
                    extra = 328 if method == "ours_recent3" else 0
                    row["questions"][0].update(base_tokens=64, extra_tokens=extra,
                                               visual_tokens=64+extra, base_positions_sha256="b"*64)
                save(run.path(method, 0), row)
            with contextlib.redirect_stdout(io.StringIO()):
                res = report(run, METHODS)
                self.assertEqual(res["methods"]["hermes"]["scores"]["micro_pct"], 100.)
                ratio = res["relative_times"]["compression_ms_per_frame_speedup_vs_hermes"]
                self.assertIsNone(ratio["rekv"])
                self.assertEqual(ratio["mukv"], 1.)
                self.assertEqual(res["methods"]["ours_recent3"]["tokens_per_question"]["extra_tokens"]["mean"], 328)
                row["questions"][0]["base_positions_sha256"] = "a"*64
                save(run.path("ours_recent3", 0), row)
                with self.assertRaisesRegex(ValueError, "different base positions"):
                    report(run, protocol.OURS)
                row = run.read("mukv", 0)
                row["questions"][0]["prefix"] = "a"*64
                save(run.path("mukv", 0), row)
                with self.assertRaisesRegex(ValueError, "different frames"):
                    report(run, METHODS)
            for invalid in ("F", "", "AB"):
                row["questions"][0]["prediction"] = invalid
                with self.assertRaises(ValueError):
                    run.validate("mukv", 0, row)
            row["questions"][0]["prediction"] = "E"
            row["run"] = "other"
            with self.assertRaises(ValueError):
                run.validate("mukv", 0, row)

    def test_source_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "modified"):
                protocol.sources("mukv", base=Path(folder))

    def test_hermes_preview_does_not_commit(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace(), "transformers": SimpleNamespace()}):
            import adapters
            class MockModel:
                def __init__(self):
                    self.kv_cache = []
                    self.token_activity_cache = [None]
                    self._position_ids_cache = [0]

                def get_video_features(self, x):
                    return SimpleNamespace(shape=(1, 196*len(x)))

                def encode_video_chunk(self, chunk):
                    self.get_video_features(chunk)
                    self.kv_cache = self.kv_cache + list(chunk)
                    self._position_ids_cache[0] += len(chunk)

                def predict_and_compress(self):
                    self.kv_cache = self.kv_cache[-2:]
                    self.token_activity_cache[0] = 2
                    self._position_ids_cache[0] = 2

                def _get_next_start_pos_per_layer(self):
                    return self._position_ids_cache.copy()

            obj = object.__new__(adapters.Hermes)
            obj.model = MockModel()
            obj.seen = obj.kv_s = obj.compression_s = 0
            with patch.object(adapters, "torch", SimpleNamespace(from_numpy=lambda x: x)), \
                    patch.object(adapters, "now", itertools.count().__next__):
                obj.write(range(3))
                self.assertEqual(obj.model.kv_cache, [0, 1, 2])
                self.assertEqual(obj.model.token_activity_cache, [None])
                self.assertEqual(obj.model._position_ids_cache, [3])
                self.assertEqual(obj.view, ([1, 2], [2]))
                obj.write(range(3, 16))
                self.assertEqual(obj.model.kv_cache, [14, 15])
                self.assertEqual(obj.model.token_activity_cache, [2])

    def test_retrieval_readout_uses_second_forward(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace(), "transformers": SimpleNamespace()}):
            import adapters
            obj = object.__new__(adapters.Backend)
            calls = []

            def hook(fn):
                calls.append(fn)
                return SimpleNamespace(remove=calls.clear)

            def answer(q, max_new_tokens):
                for index in (0, 4):
                    logits = np.eye(5)[index].reshape(1, 1, 5).view(Tensor)
                    calls[0](None, None, SimpleNamespace(logits=logits))

            class Tensor(np.ndarray):
                def detach(self):
                    return self

                def clone(self):
                    return self.copy()

                def float(self):
                    return self

            obj.model = SimpleNamespace(language_model=SimpleNamespace(register_forward_hook=hook),
                                        question_answering=answer, get_prompt=lambda x: x)
            obj.labels = list(range(5))
            with patch.object(adapters, "torch", SimpleNamespace(isfinite=np.isfinite)):
                self.assertEqual(obj.answer(question(1, 1)), "E")
            self.assertEqual(calls, [])

    def test_mukv_segment_carry(self):
        with patch.dict(sys.modules, {"torch": SimpleNamespace(), "transformers": SimpleNamespace()}):
            import adapters
            obj = object.__new__(adapters.MuKV)
            obj.pending = None
            obj.kv_s = obj.compression_s = 0.
            blocks = {49: [], 196: [], 784: []}
            forwards = []

            class Tensor(np.ndarray):
                def contiguous(self):
                    return self

                def clone(self):
                    return self.copy()

            def encode(f, size):
                for block in f.reshape(-1, size):
                    blocks[size].append(block.tolist())
                    forwards.append(0.)

            def combine(xs, dim):
                return np.concatenate(xs, axis=dim).view(Tensor)

            obj.model = SimpleNamespace(_get_video_features=lambda x: x, language_model=None,
                                        _encode_granularity_chunk_with_compression=encode)
            with patch.object(adapters, "pixels", lambda m, f: np.repeat(f, 196)[None, :, None].view(Tensor)), \
                    patch.object(adapters, "now", itertools.count().__next__), \
                    patch.object(adapters, "measure_prefill", lambda lm: contextlib.nullcontext(forwards)), \
                    patch.object(adapters, "torch", SimpleNamespace(cat=combine)):
                for chunk in ([0], [1, 2], [3, 4], [5, 6, 7]):
                    forwards.clear()
                    obj.write(chunk)
            self.assertEqual([len(b) for b in blocks.values()], [32, 8, 2])
            self.assertEqual(blocks[784][1][::196], [4, 5, 6, 7])
            self.assertIsNone(obj.pending)


if __name__ == "__main__":
    unittest.main()
