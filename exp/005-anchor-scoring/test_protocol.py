"""Synthetic invariants for experiment 005; no torch, checkpoints or video files."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from policies import (CELLS, GROUPS, History, METHODS, SEEDS, oldest, percentile_ticks,
                      select_anchors, spatial_scores, temporal_scores)
from summary import coverage, efficiency, scores


def sample(rng, n=4):
    raw = rng.integers(0, 500, n*CELLS).astype(np.float32)
    keys = rng.normal(size=(n, CELLS, 8)).astype(np.float32)
    unit = keys / np.linalg.norm(keys, axis=-1, keepdims=True)
    return raw, keys, lambda: unit


class ScoringTests(unittest.TestCase):
    def test_spatial_no_row_wrap_and_valid_degree(self):
        keys = np.zeros((1, CELLS, 2), dtype=np.float32)
        keys[0, 13] = (3, 4)
        x = spatial_scores(keys)[0]
        self.assertEqual(x[14], 0)
        self.assertEqual(x[13], 5)
        self.assertAlmostEqual(float(x[12]), 5/3)
        self.assertAlmostEqual(float(x[27]), 5/3)
        self.assertEqual(np.count_nonzero(x), 3)

    def test_temporal_including_window_boundary(self):
        units = np.zeros((4, CELLS, 2), dtype=np.float32)
        units[:, :, 0] = 1
        units[1, 8] = (0, 1)
        units[3, 9] = (-1, 0)
        distances = temporal_scores(units, units[3])
        self.assertEqual(distances[:, 8].tolist(), [0, 1, 1, 0])
        self.assertEqual(distances[:, 9].tolist(), [2, 0, 0, 2])

    def test_fusion_and_rank_change(self):
        raw, keys, vision = sample(np.random.default_rng(24))
        r = raw.reshape(4, CELLS)
        h = History("clip")
        first = h.maps(r, keys, vision)
        for method in ("temporal", "joint", "change"):
            np.testing.assert_array_equal(first[method][0], r[0])
        h.frame = 4
        second = h.maps(r, keys, vision)
        for i in range(4):
            a = percentile_ticks(second["spatial"])[i]
            b = percentile_ticks(second["temporal"])[i]
            np.testing.assert_array_equal(second["joint"][i], (a+b)*0.5)
            ticks = percentile_ticks(r)
            np.testing.assert_array_equal(second["change"][i], np.abs(ticks[i] - ticks[i-1]))
        np.testing.assert_allclose(second["temporal"][0],
                                   1 - (vision()[0]*vision()[-1]).sum(-1), atol=1e-6)
        self.assertTrue(np.all(percentile_ticks(np.ones((1, CELLS))) == CELLS-1))

    def test_not_all_methods_pick_the_same_anchors(self):
        raw, keys, vision = sample(np.random.default_rng(42))
        h = History("clip")
        maps = h.maps(raw.reshape(4, CELLS), keys, vision)
        anchors = [tuple(select_anchors(maps[m], [0, 8, 8, 16])[2]) for m in METHODS]
        self.assertEqual(len(set(anchors)), 5)

    def test_oldest_uses_only_eligible_positions_and_times(self):
        last = np.arange(CELLS)
        last[[10, 11]] = -1
        extra = oldest(last, np.array([0, 10]), 3, np.arange(CELLS)[::-1], 200)
        self.assertEqual(extra.tolist(), [11, 1, 2])
        self.assertTrue(np.all(last[[0, 10, 11, 1, 2]] == 200))
        oldest(last, np.array([3]), 0, np.arange(CELLS), 201)
        self.assertEqual(last[3], 201)

    def test_002_parity_and_both_frame_quotas(self):
        path = Path(__file__).resolve().parents[1] / "002-position-history/policies.py"
        spec = importlib.util.spec_from_file_location("baseline", path)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        ref = baseline.PositionHistory("clip")
        rng = np.random.default_rng(1)
        h = History("clip")
        for n in (1, 2, 3, 4, 4, 4, 4, 1, 4, 4, 4, 4):
            raw, keys, vision = sample(rng, n)
            if n == 2:
                raw[:] = 0  # all anchors and supplements must come from frame 0
            ranked = np.argsort(-raw, kind="stable")
            aq = np.bincount(ranked[:32]//CELLS, minlength=n)
            eq = np.bincount(ranked[32:64]//CELLS, minlength=n)
            # Score from the same prior state without modifying the actual history.
            from copy import deepcopy
            maps = deepcopy(h).maps(raw.reshape(n, CELLS), keys, vision)
            expected = ref.choose(raw)
            out = h.choose(raw, keys, vision)
            self.assertEqual(set(out), set(GROUPS))
            for seed in SEEDS:
                self.assertEqual(out[f"original-{seed}"], expected[f"oldest-{seed}"])
                self.assertEqual(h.totals[f"original-{seed}"], ref.totals[f"oldest-{seed}"])
            for g, ids in out.items():
                self.assertEqual(len(ids), 64)
                self.assertEqual(ids, sorted(set(ids)))
                m = g.split("-")[0]
                for i in range(n):
                    want = set(np.argsort(-maps[m][i], kind="stable")[:aq[i]])
                    got = {idx % CELLS for idx in ids if idx // CELLS == i}
                    self.assertTrue(want <= got)
                    self.assertEqual(len(got-want), eq[i])

    def test_partial_windows_and_standalone_parity(self):
        rng = np.random.default_rng(9)
        h, clean = History("v"), History("v")
        singles = [History("v", (m,), (42,)) for m in METHODS]
        for _ in range(9):
            raw, keys, vision = sample(rng)
            for n in (1, 2, 2, 3):
                h.choose(raw[:n*CELLS], keys[:n], lambda: vision()[:n])
            out = h.choose(raw, keys, vision)
            self.assertEqual(out, clean.choose(raw, keys, vision))
            for m, one in zip(METHODS, singles):
                g = m + "-42"
                self.assertEqual(out[g], one.choose(raw, keys, vision)[g])
        self.assertEqual(h.changed, clean.changed)
        self.assertEqual(h.totals, clean.totals)
        self.assertEqual(h.changed["all"]["original-42"], 0)
        self.assertGreater(h.changed["anchors"]["change-42"], 0)
        self.assertGreater(h.changed["extras"]["change-42"], 0)

    def test_statistics(self):
        hist = History("v")
        hist.choose(*sample(np.random.default_rng(7)))
        pred = {g: ("A" if g == "joint-42" else "B") for g in GROUPS}
        row = dict(questions=[dict(predictions=pred, answer="A")], diagnostics=hist.diagnostics())
        cfg = dict(bootstrap_replicates=2000, bootstrap_seed=42)
        records = [row, row]
        s = scores(records, cfg)
        self.assertEqual(s["questions"], 2)
        self.assertAlmostEqual(s["paired"]["joint-original"]["delta_pp"], 100/3)
        self.assertIsNone(scores([row], cfg)["paired"]["change-original"]["ci95_pp"])
        self.assertIn("bonferroni_ci98_75_pp", s["paired"]["change-original"])
        self.assertEqual(coverage(records)["changed_vs_original_pct"]["all"]["original"], 0)
        costs = efficiency(records)["by_method"]
        self.assertEqual(costs["original"]["extra_score_ms"], 0)
        self.assertEqual(costs["temporal"]["state_payload_bytes"], CELLS*(8+4*8))


if __name__ == "__main__":
    unittest.main()
