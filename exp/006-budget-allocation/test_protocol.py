"""Synthetic budget, causality, no-prefill and dispatch tests."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from launch import devices, plan
from policies import (ARMS, CELLS, GROUPS, History, METHODS, SEEDS, global_quota,
                      select_anchors, temporal_scores, uniform_quota)
from summary import coverage, efficiency, scores


def sample(rng, n=4):
    keys = rng.integers(0, 50, size=(n, CELLS)).astype(np.float32)
    x = rng.normal(size=(n, CELLS, 8)).astype(np.float32)
    return keys, x / np.linalg.norm(x, axis=-1, keepdims=True)


def forbidden():
    raise AssertionError("Unused score path called")


class PolicyTests(unittest.TestCase):
    def test_uniform_and_partial(self):
        for n in range(1, 5):
            a, b = uniform_quota(n)
            self.assertEqual((sum(a), sum(b)), (32, 32))
            for counts in (a, b, a+b):
                self.assertLessEqual(max(counts)-min(counts), 1)
        self.assertEqual((a+b).tolist(), [16]*4)

    def test_raw_global_time_top32_and_oldest_budget(self):
        x = np.zeros((4, CELLS))
        x[2, :28], x[0, :4], x[1, :32] = 2, 1.5, 1
        a, e = global_quota(x)
        self.assertEqual(a.tolist(), [4, 0, 28, 0])
        self.assertEqual(e.tolist(), [0, 32, 0, 0])
        top = [i*CELLS + int(j) for i, row in enumerate(select_anchors(x, a)) for j in row]
        self.assertEqual(set(top), set(np.argsort(-x.ravel(), kind="stable")[:32]))
        # All positions tied: prefer earlier frames, never normalize per frame.
        a, e = global_quota(np.zeros_like(x))
        self.assertEqual((a+e).tolist(), [64, 0, 0, 0])

    def test_temporal_cold_start_and_boundary(self):
        x = np.zeros((4, CELLS, 2), dtype=np.float32)
        x[:, :, 0] = 1
        x[0, 0] = [0, 1]
        x[-1, 1] = [-1, 0]
        result = temporal_scores(x, None)
        self.assertGreater(result[0, 0], result[0, 1])
        self.assertEqual(result[:, 1].tolist(), [result[0, 1], 0, 0, 2])
        self.assertEqual(temporal_scores(x, x[-1])[0, 1], 2)

    def test_vision_only_and_key_only_including_start(self):
        rng = np.random.default_rng(12)
        for method in METHODS:
            h = History("a", (method,), (42,))
            for n in (1, 4, 3, 4):
                key, unit = sample(rng, n)
                k = forbidden if method in ("uniform_time", "time_time") else lambda: key
                v = forbidden if method in ("key_key", "uniform_key") else lambda: unit
                h.choose(n, k, v)

    def test_actual_budget_and_original_parity(self):
        spec = importlib.util.spec_from_file_location("oldest002",
            Path(__file__).resolve().parents[1]/"002-position-history/policies.py")
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        original, h = ref.PositionHistory("clip"), History("clip")
        rng = np.random.default_rng(8)
        for n in (1, 2, 3, 4, 4, 4, 4, 1, 4, 4):
            k, x = sample(rng, n)
            t = temporal_scores(x, h.previous_vision)
            maps = dict(key=k, time=t)
            expected = original.choose(k.ravel())
            out = h.choose(n, lambda: k, lambda: x)
            self.assertEqual(set(out), set(GROUPS))
            for seed in SEEDS:
                self.assertEqual(out[f"key_key-{seed}"], expected[f"oldest-{seed}"])
            for g, ids in out.items():
                self.assertEqual(len(ids), 64)
                self.assertEqual(ids, sorted(set(ids)))
                source, anchor = ARMS[g.split("-")[0]]
                a, e = uniform_quota(n) if source == "uniform" else global_quota(maps[source])
                for f in range(n):
                    cells = {i % CELLS for i in ids if i // CELLS == f}
                    want = set(np.argsort(-maps[anchor][f], kind="stable")[:a[f]])
                    self.assertTrue(want <= cells)
                    self.assertEqual(len(cells-want), e[f])

    def test_preview_and_profile_parity(self):
        preview, clean = History("a"), History("a")
        singles = {m: History("a", (m,), (42,)) for m in METHODS}
        rng = np.random.default_rng(9)
        for _ in range(6):
            k, x = sample(rng)
            for n in (1, 2, 2, 3):
                preview.choose(n, lambda: k[:n], lambda: x[:n])
            out = preview.choose(4, lambda: k, lambda: x)
            self.assertEqual(out, clean.choose(4, lambda: k, lambda: x))
            for m, h in singles.items():
                g = m+"-42"
                self.assertEqual(out[g], h.choose(4, lambda: k, lambda: x)[g])
        self.assertEqual(preview.diagnostics()["quota_hist"], clean.diagnostics()["quota_hist"])
        self.assertEqual(clean.totals, preview.totals)

    def test_stats(self):
        k, x = sample(np.random.default_rng(5))
        h = History("a")
        h.choose(4, lambda: k, lambda: x)
        pred = {g: "A" if g == "time_time-42" else "B" for g in GROUPS}
        records = [dict(questions=[dict(answer="A", predictions=pred)], diagnostics=h.diagnostics())]*2
        s = scores(records, dict(bootstrap_replicates=2000, bootstrap_seed=42))
        self.assertAlmostEqual(s["paired"]["time_time-key_key"]["delta_pp"], 100/3)
        dist = coverage(records)["frame_budgets"]["uniform"]["total"]
        self.assertEqual(dist["std"], 0)
        self.assertEqual(dist["mean_by_frame"], [16]*4)
        for m, row in efficiency(records)["by_method"].items():
            if m in ("uniform_time", "time_time"):
                self.assertEqual(row["key_prefill_and_score_ms"], 0)


class DispatchTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_snapshot_and_safety(self):
        main, extra = devices("5,6,7"), devices("0,1,2,3,4")
        snap = {str(i): (f"GPU-{i}", f, 0, "NVIDIA A100-SXM4-80GB")
                for i, f in enumerate([35285, 22309, 22313, 22313, 22313, 81916, 81916, 81916])}
        self.assertEqual(len(plan(main, extra, [snap, snap], 2)), 11)
        busy = dict(snap)
        busy["2"] = ("GPU-2", 22313, 95, "A100")
        busy["3"] = ("GPU-3", 17000, 0, "A100")
        self.assertEqual([i for i, _, _ in plan(main, extra, [busy, snap], 1)], main+["0","1","4"])
        os.environ["CUDA_VISIBLE_DEVICES"] = "5,7"
        self.assertEqual([i for i, _, _ in plan(main, extra, [snap, snap], 1)], ["5","7"])


if __name__ == "__main__":
    unittest.main()
