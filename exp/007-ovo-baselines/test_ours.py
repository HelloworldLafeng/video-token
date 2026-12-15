"""Exercise the real 001 memory and 006 selector with synthetic token IDs, no GPU."""
import importlib
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


class Tensor(np.ndarray):
    def cpu(self):
        return self

    def clone(self):
        return self.copy()

    def to(self, device):
        return self

    def flatten(self, start, end):
        assert (start, end) == (0, 1)
        return self.reshape(-1, self.shape[-1])


def cat(tensors, dim=0):
    return np.concatenate(tensors, axis=dim).view(Tensor)


def load_ours():
    # Replace just the heavy libraries. No production selector or memory mocks.
    torch = SimpleNamespace(Tensor=Tensor, cat=cat, inference_mode=lambda: lambda f: f,
                            tensor=lambda x, device: np.asarray(x))
    torch.nn = SimpleNamespace(functional=SimpleNamespace())
    transformers = SimpleNamespace(AutoTokenizer=None, LlavaOnevisionForConditionalGeneration=None,
                                   LlavaOnevisionProcessor=None)
    with patch.dict(sys.modules, {"torch": torch, "torch.nn": torch.nn, "torch.nn.functional": torch.nn.functional,
                                 "transformers": transformers, "av": SimpleNamespace()}):
        return importlib.import_module("ours")


ours = load_ours()


def features(n):
    grid = np.random.default_rng(13).normal(size=(n, 196, 5)).astype("float32")
    units = grid / np.linalg.norm(grid, axis=-1, keepdims=True)
    # Projected embeddings encode the absolute (frame, cell) for exact readout checks.
    return units.view(Tensor), np.arange(n * 196).reshape(n, 196, 1).view(Tensor)


class OursTests(unittest.TestCase):
    def assert_views(self, base, recent):
        sparse, b = base.read()
        dense, r = recent.read()
        self.assertEqual(b["base_positions_sha256"], r["base_positions_sha256"])
        self.assertEqual(b["extra_tokens"], 0)
        n = base.seen
        self.assertEqual(len(sparse), min((n+3)//4, 64) * 64)
        tail = np.arange(max(0, n-3)*196, n*196)
        expected = np.union1d(sparse[:, 0], tail)
        np.testing.assert_array_equal(dense[:, 0], expected)
        self.assertEqual(r["extra_tokens"], len(expected) - len(sparse))
        self.assertLessEqual(len(dense), 4096 + 588)
        self.assertEqual(len(recent.recent), min(3, n))
        self.assertIsNone(base.recent)
        np.testing.assert_array_equal(base.history.last["time_time-42"], recent.history.last["time_time-42"])

    def test_partial_full_and_cross_window(self):
        x, p = features(25)
        a, b = (ours.VisualMemory("video", keep) for keep in (0, 3))
        for i in range(25):
            for state in a, b:
                state.write(x[i:i+1], p[i:i+1])
                self.assertEqual(state.history.frame, ((i+1)//4)*4)
                if i < 3:
                    self.assertTrue(np.all(state.history.last["time_time-42"] == -1))
            self.assert_views(a, b)
            first, stats = b.read()
            second, again = b.read()
            np.testing.assert_array_equal(first, second)
            self.assertEqual(stats, again)

    def test_prefix_queries_do_not_change_full_windows(self):
        x, p = features(36)
        a = ours.VisualMemory("video", 0)
        b = ours.VisualMemory("video", 3)
        for start in range(0, 36, 16):
            a.write(x[start:start+16], p[start:start+16])
        start = 0
        for stop in [1, 2, 7, 15, 16, 29, 32, 35, 36]:
            b.write(x[start:stop], p[start:stop])
            b.read()
            start = stop
        self.assert_views(a, b)
        # Independent 006 E replay gives exactly the same original selections.
        history = ours.History("video", ("time_time",), (42,))
        selected = []
        for i in range(0, 36, 4):
            ids = history.choose(4, None, lambda: x[i:i+4])["time_time-42"]
            selected.extend(i * 196 + j for j in ids)
        np.testing.assert_array_equal(a.read()[0][:, 0], selected)

    def test_previous_window_can_be_evicted(self):
        x, p = features(4*150+1)
        a, b = (ours.VisualMemory("long-video", keep) for keep in (0, 3))
        evicted = False
        for i in range(0, len(x), 4):
            for state in (a, b):
                state.write(x[i:i+1], p[i:i+1])
            self.assert_views(a, b)
            if i >= 256 and a.read()[0][-65, 0] < (i-4)*196:
                evicted = True
                self.assertEqual(b.read()[1]["extra_tokens"], 3*196 - 64)
            if i+1 < len(x):
                for state in (a, b):
                    state.write(x[i+1:i+4], p[i+1:i+4])
                self.assert_views(a, b)
        self.assertTrue(evicted)
        self.assertEqual(len(b.memory.older), 63)

    def test_zero_quota_frames_and_full_588_extra(self):
        x, p = features(4)
        x[:] = 0
        x[:, :, 0] = 1
        # All scores tie, so all 64 places are in the first frame.
        a, b = (ours.VisualMemory("video", keep) for keep in (0, 3))
        for state in (a, b):
            state.write(x, p)
        self.assert_views(a, b)
        self.assertEqual(b.read()[1]["extra_tokens"], 588)

    def test_answer_reads_deduplicated_context_and_resets_per_video(self):
        captured = []

        def forward(inputs_embeds, use_cache):
            self.assertFalse(use_cache)
            captured.append(inputs_embeds[0, :, 0])
            return SimpleNamespace(last_hidden_state=inputs_embeds)

        adapter = object.__new__(ours.Ours)
        adapter.keep = 3
        adapter.model = SimpleNamespace(
            device="cpu", config=SimpleNamespace(video_token_index=999),
            get_input_embeddings=lambda: lambda ids: ids[:, :, None],
            image_newline=SimpleNamespace(view=lambda *shape: np.array([-2]).reshape(shape)),
            language_model=SimpleNamespace(model=forward, lm_head=lambda x: x))
        adapter.reset("one")
        units, grid = features(5)
        adapter.state.write(units, grid)
        adapter.first_logits({"prompt": [-1, 999, -3]})
        tokens = captured[0][1:-2]
        np.testing.assert_array_equal(captured[0][[0, -2, -1]], [-1, -2, -3])
        np.testing.assert_array_equal(tokens[-588:], np.arange(392, 980))
        self.assertTrue((np.diff(tokens) > 0).all())
        self.assertEqual(adapter.read_stats()["visual_tokens"], len(tokens))
        adapter.reset("two")
        self.assertIsNone(adapter.state.recent)
        self.assertIsNone(adapter.state.pending)
        self.assertIsNone(adapter.state.memory.last)
        self.assertIsNone(adapter.read_stats())


if __name__ == "__main__":
    unittest.main()
