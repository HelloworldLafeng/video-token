"""Synthetic checks for the 004 ranking, selection and reporting contracts."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from policies import (AgePolicy, CELLS, GROUPS, History, METHODS, SEEDS, UNIT,
                      permutation, percentile_ticks)
from summary import efficiency, scores

ALL = np.arange(CELLS)
NONE = ALL[:0]


class PolicyTests(unittest.TestCase):
    def test_percentiles_ties_and_frame_locality(self):
        values = np.tile(ALL, (3, 1))
        values[1, :] = 7
        values[2, :2] = 1
        p = percentile_ticks(values)
        np.testing.assert_array_equal(p[0], 2*ALL)
        np.testing.assert_array_equal(p[1], np.full(CELLS, UNIT//2))
        self.assertEqual(p[2, :3].tolist(), [1, 1, 4])
        self.assertEqual(p[2, -1], UNIT)

    def test_selection_signal_and_dynamic_carry(self):
        # First select all cells. Then 0 rises, then holds; 1 moves only later.
        initial = np.zeros(CELLS, dtype=np.int32)
        first = initial.copy()
        first[0] = UNIT
        second = first.copy()
        second[1] = UNIT//2
        winners = {}
        for m in METHODS:
            state = AgePolicy(m)
            state.step(initial, ALL, 0, ALL)
            state.step(first, NONE, 0, ALL)
            winners[m] = int(state.step(second, NONE, 1, ALL)[0])
            self.assertEqual(state.age[winners[m]], 0)
        self.assertEqual(winners, dict(oldest=0, current=0, previous=1, selected=0, dynamic=0))

    def test_reference_and_reset_on_anchor_or_supplement(self):
        x = np.zeros(CELLS, dtype=np.int32)
        last = AgePolicy("selected")
        dynamic = AgePolicy("dynamic")
        for policy in (last, dynamic):
            policy.step(x, ALL, 0, ALL)
            policy.step(x+UNIT, ALL[:1], 1, ALL)
            self.assertEqual(policy.age[:2].tolist(), [0, 0])
        self.assertEqual(last.signal.reference[:3].tolist(), [UNIT, UNIT, 0])
        self.assertEqual(dynamic.signal.reference[:3].tolist(), [UNIT]*3)
        self.assertEqual(dynamic.age[2], 3*UNIT)
        dynamic.step(x+UNIT, NONE, 0, ALL)
        self.assertEqual(dynamic.age[2], 4*UNIT)
        self.assertEqual(dynamic.age[0], UNIT)

    def test_never_selected_first_and_zero_weight(self):
        for m in METHODS:
            state = AgePolicy(m)
            state.step(ALL, ALL[:-1], 0, ALL)
            self.assertEqual(state.step(ALL[::-1], NONE, 1, ALL)[0], CELLS-1)
        states = [AgePolicy(m, weight=0) for m in METHODS]
        for t in range(40):
            order = permutation("test", 42, t)
            choices = [p.step(2*order, order[-5:], 10, order).tolist() for p in states]
            self.assertTrue(all(c == choices[0] for c in choices))

    def test_budget_and_exact_002_control(self):
        path = Path(__file__).resolve().parents[1] / "002-position-history/policies.py"
        spec = importlib.util.spec_from_file_location("baseline", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        control = mod.PositionHistory("clip")
        h = History("clip")
        rng = np.random.default_rng(1)
        for n in (1, 2, 3, 4, 4, 4, 4, 2, 4, 4, 4):
            raw = rng.integers(0, 70, n*CELLS)
            ranked = np.argsort(-raw, kind="stable")
            quotas = np.bincount(ranked[:64]//CELLS, minlength=n)
            out = h.choose(raw)
            expected = control.choose(raw)
            self.assertEqual(set(out), set(GROUPS))
            for key, ids in out.items():
                self.assertEqual(len(ids), 64)
                self.assertEqual(ids, sorted(set(ids)))
                self.assertTrue(set(ranked[:32]).issubset(ids))
                np.testing.assert_array_equal(np.bincount(np.array(ids)//CELLS, minlength=n), quotas)
                if key.startswith("oldest-"):
                    self.assertEqual(ids, expected[key])
                    self.assertEqual(h.changed[key], 0)

    def test_no_partial_commit_and_standalone_parity(self):
        rng = np.random.default_rng(11)
        preview, clean = History("v"), History("v")
        singles = [History("v", (m,), (42,)) for m in METHODS]
        for _ in range(12):
            raw = rng.random(4*CELLS)
            for n in (1, 2, 2, 3):
                preview.choose(raw[:n*CELLS])
            result = preview.choose(raw)
            self.assertEqual(result, clean.choose(raw))
            for m, h in zip(METHODS, singles):
                self.assertEqual(h.choose(raw)[m+"-42"], result[m+"-42"])
        self.assertEqual(preview.totals, clean.totals)
        self.assertEqual(preview.changed, clean.changed)
        self.assertGreater(clean.changed["dynamic-42"], 0)
        self.assertEqual(clean.states["dynamic-42"].state_bytes(), 2*4*CELLS)


class ReportTests(unittest.TestCase):
    def test_video_pairs_and_scalar_costs(self):
        history = History("v")
        history.choose(ALL)
        pred = {g: ("A" if g == "dynamic-42" else "B") for g in GROUPS}
        record = dict(questions=[dict(answer="A", predictions=pred)], diagnostics=history.diagnostics())
        cfg = dict(bootstrap_replicates=2000, bootstrap_seed=42)
        result = scores([record, record], cfg)
        self.assertEqual(result["questions"], 2)
        self.assertAlmostEqual(result["paired"]["dynamic-oldest"]["delta_pp"], 100/len(SEEDS))
        self.assertIsNone(scores([record], cfg)["paired"]["dynamic-oldest"]["ci95_pp"])
        timing = efficiency([record])
        for m, info in timing["by_method"].items():
            overhead = 0 if m == "oldest" else timing["percentile_ms_per_call"]
            self.assertAlmostEqual(info["selector_plus_rank_ms_per_call"],
                                   info["selector_cpu_ms_per_call"] + overhead)


if __name__ == "__main__":
    unittest.main()
