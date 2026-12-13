"""Synthetic contract checks. No video, GPU or model required."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from policies import CELLS, GROUPS, History, Policy, VisualState, order
from summary import scores, efficiency


def unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


class PolicyTests(unittest.TestCase):
    def test_weighted_mean_and_cold_start(self):
        h = VisualState("mean", 2)
        x = np.array([[1, 0], [0, 1], [0, 1]], dtype=np.float32)
        ids = np.arange(3)
        self.assertEqual(h.similarity(x, ids)[1], 0)
        h.update(x, ids[:2])
        h.update(x, ids[2:])
        np.testing.assert_allclose(h.mean, [1/3, 2/3])
        sim, n = h.similarity(x, ids)
        np.testing.assert_allclose(sim, [1/np.sqrt(5), 2/np.sqrt(5), 2/np.sqrt(5)])
        self.assertEqual(n, 3)

    def test_candidate_vs_latest_selected_only(self):
        h = Policy("same", 2)
        x = np.tile(np.array([1, 0], dtype=np.float32), (CELLS, 1))
        empty = np.array([], dtype=int)
        seq = np.arange(CELLS)
        h.step(x, seq, 0, 0, seq, None)
        x[7] = [-1, 0]
        x[8] = [0, 1]
        extra, pairs, _ = h.step(x, empty, 1, 1, seq, None)
        self.assertEqual(extra.tolist(), [7])
        self.assertEqual(pairs, CELLS)
        self.assertEqual(h.step(x, empty, 1, 2, seq, None)[0].tolist(), [8])

    def test_local_clips_and_uses_most_similar(self):
        x = unit(np.random.default_rng(4).normal(size=(CELLS, 8)))
        h = VisualState("local", 8)
        h.update(x, np.array([13, 15, 29]))
        x[14] = x[13]  # previous row's right edge cannot match
        sim, pairs = h.similarity(x, np.array([14, 195]))
        self.assertEqual(pairs, 2)
        self.assertAlmostEqual(sim[0], max(x[14] @ x[15], x[14] @ x[29]), places=6)
        self.assertTrue(np.isneginf(sim[1]))
        h.update(x, np.arange(CELLS))
        self.assertEqual(h.similarity(x, np.array([0, 1, 15]))[1], 4+6+9)

    def test_control_matches_002_and_preselection_is_shared(self):
        path = Path(__file__).resolve().parents[1] / "002-position-history/policies.py"
        spec = importlib.util.spec_from_file_location("old", path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        control = old.PositionHistory("clip")
        h = History("clip")
        rng = np.random.default_rng(5)
        for n in (1, 3, 4, 4, 4, 4):
            x = rng.normal(size=n*CELLS)
            y = h.choose(x, unit(rng.normal(size=(n, CELLS, 12))))
            ref = control.choose(x)
            ranked = np.argsort(-x)
            quota = np.bincount(ranked[:64]//CELLS, minlength=n)
            self.assertEqual(set(y), set(GROUPS))
            for g, ids in y.items():
                self.assertEqual(len(ids), 64)
                self.assertEqual(ids, sorted(set(ids)))
                self.assertTrue(set(ranked[:32]) <= set(ids))
                np.testing.assert_array_equal(np.bincount(np.array(ids)//CELLS, minlength=n), quota)
                seed = g.split("-")[-1]
                self.assertEqual(y["oldest-"+seed], ref["oldest-"+seed])
                if g.startswith("pre_"):
                    np.testing.assert_array_equal(h.states[g].last, control.last[int(seed)])
                    self.assertLessEqual(h.costs[g]["candidates"], 64*h.window_calls)

    def test_pre_candidates_and_pairs(self):
        h = History("clip", ("pre_same", "pre_local", "pre_mean", "pre_random"), (42,))
        rng = np.random.default_rng(3)
        x = unit(rng.normal(size=(4, CELLS, 12)))
        ranked = np.zeros(4*CELLS)
        ranked[:32] = 2
        ranked[CELLS:CELLS+32] = 1
        y = h.choose(ranked, x)
        pool = [i for i in order("clip", 42, 1) if i >= 32][:64]
        for g, ids in y.items():
            self.assertTrue({i-CELLS for i in ids[32:]} <= set(pool))
        self.assertEqual(h.costs["pre_mean-42"]["pairs"], 64)
        self.assertEqual(h.costs["pre_same-42"]["pairs"], 0)
        self.assertEqual(h.costs["pre_random-42"]["pairs"], 0)
        self.assertEqual(h.states["pre_mean-42"].visual.count, 64)

    def test_partial_windows_and_profile_equivalence(self):
        rng = np.random.default_rng(17)
        h, clean = History("a"), History("a")
        single = History("a", ("pre_local",), (42,))
        for _ in range(5):
            scores0 = rng.random(4*CELLS)
            x = unit(rng.normal(size=(4, CELLS, 16)))
            for n in (1, 2, 3):
                h.choose(scores0[:n*CELLS], x[:n])
            actual = h.choose(scores0, x)
            self.assertEqual(actual, clean.choose(scores0, x))
            self.assertEqual(actual["pre_local-42"], single.choose(scores0, x)["pre_local-42"])
        self.assertEqual(h.totals, clean.totals)

    def test_statistics(self):
        h = History("sample")
        h.choose(np.arange(CELLS), np.ones((1, CELLS, 1), dtype=np.float32))
        pred = {g: ("A" if g == "pre_same-42" else "B") for g in GROUPS}
        records = [dict(questions=[dict(predictions=pred, answer="A")], diagnostics=h.diagnostics())]
        s = scores(records, dict(bootstrap_seed=42, bootstrap_replicates=2000))
        self.assertAlmostEqual(s["paired"]["pre_same-pre_random"]["delta_pp"], 100/3)
        self.assertIsNone(s["paired"]["local-same"]["ci95_pp"])
        self.assertEqual(efficiency(records)["by_method"]["pre_local"]["candidates_per_call"], 64)


if __name__ == "__main__":
    unittest.main()
