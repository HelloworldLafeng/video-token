"""Synthetic checks only. No torch, videos or model required."""
import unittest

import numpy as np

from policies import BUDGET, CELLS, GROUPS, SEEDS, PositionHistory, permutation
from summary import scores


class SelectionTests(unittest.TestCase):
    def test_budget_and_quota(self):
        rng = np.random.default_rng(0)
        history = PositionHistory("example")
        for n in (1, 2, 3, 4, 4):
            x = rng.random(n*CELLS)
            ranked = np.argsort(-x, kind="stable")
            target = np.bincount(ranked[:64] // CELLS, minlength=n)
            selected = history.choose(x)
            self.assertEqual(set(selected), set(GROUPS))
            for ids in selected.values():
                self.assertEqual(len(ids), BUDGET)
                self.assertEqual(ids, sorted(set(ids)))
                self.assertTrue(set(ranked[:32]).issubset(ids))
                np.testing.assert_array_equal(np.bincount(np.array(ids)//CELLS, minlength=n),
                                              target)

    def test_repeated_frame_and_tie_breaks(self):
        # All frames have the same 8 anchors and 8 supplemental slots.
        x = np.tile(np.r_[np.full(8, 2), np.ones(8), np.zeros(CELLS-16)], 4)
        h = PositionHistory("clip")
        for w in range(4):
            result = h.choose(x)
            for seed in SEEDS:
                for f in range(4):
                    t = 4*w+f
                    def extras(method):
                        return [i % CELLS for i in result[f"{method}-{seed}"]
                                if i // CELLS == f and i % CELLS >= 8]
                    for method, stamp in (("fixed", 0), ("fresh", t)):
                        p = permutation("clip", seed, stamp)
                        self.assertEqual(extras(method), sorted(p[p >= 8][:8].tolist()))
                    if t == 0:
                        self.assertEqual(extras("fresh"), extras("oldest"))
        self.assertEqual(h.coverage()["blocks"], 1)
        for seed in SEEDS:
            self.assertEqual(h.totals[f"fixed-{seed}"], 8)
            self.assertEqual(h.totals[f"oldest-{seed}"], 128)
            self.assertTrue(np.all(h.last[seed][:8] == 15))

    def test_no_quota_and_oldest_not_just_unseen(self):
        x = np.zeros(4*CELLS)
        x[:32] = 2
        x[CELLS:CELLS+32] = 1
        h = PositionHistory("clip")
        h.frame = CELLS
        for s in SEEDS:
            h.last[s][:] = np.arange(CELLS)
        result = h.choose(x)
        for s in SEEDS:
            # Frame 0 has anchors but no extras. Its cells must be recent in frame 1.
            self.assertEqual(result[f"oldest-{s}"][32:], list(range(CELLS+32, CELLS+64)))

    def test_partial_windows_never_advance_history(self):
        a, b = PositionHistory("clip"), PositionHistory("clip")
        rng = np.random.default_rng(123)
        for _ in range(10):
            x = rng.random(4*CELLS)
            for n in (1, 2, 2, 3):
                self.assertEqual(a.choose(x[:n*CELLS]), a.choose(x[:n*CELLS]))
            self.assertEqual(a.choose(x), b.choose(x))
            self.assertEqual(a.coverage(), b.coverage())
            self.assertEqual(a.frame, b.frame)


class SummaryTests(unittest.TestCase):
    def test_paired_units(self):
        def row(correct):
            return dict(answer="A", predictions={g: "A" if g in correct else "B" for g in GROUPS})
        records = [dict(questions=[row({"fresh-42", "oldest-42"})]),
                   dict(questions=[row(set(GROUPS)), row(set())])]
        cfg = dict(bootstrap_replicates=2000, bootstrap_seed=42)
        s = scores(records, cfg)
        self.assertEqual((s["videos"], s["questions"]), (2, 3))
        self.assertAlmostEqual(s["paired"]["fresh-fixed"]["delta_pp"], 100/9)
        self.assertEqual(s["paired"]["oldest-fresh"]["ci95_pp"], [0.0, 0.0])
        self.assertIsNone(scores(records[:1], cfg)["paired"]["fresh-fixed"]["ci95_pp"])


if __name__ == "__main__":
    unittest.main()
