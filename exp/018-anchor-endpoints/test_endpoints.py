"""CPU-only synthetic checks. No model, video, or ground-truth annotation is required."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import execute018
import main018
import plan018 as plan
import report018
from plan018 import EndpointHistory, HERE, OURS, TRIALS, Study, check_quotas, ovo, same_layout
from policies import History, permutation, temporal_scores


def inputs(n):
    grid = np.random.default_rng(18).normal(size=(n, 196, 5)).astype("float32")
    return grid / np.linalg.norm(grid, axis=-1, keepdims=True)


def choose(h, grid):
    values = h.choose(len(grid), None, lambda: grid)[h.groups[0]]
    assert len(values) == len(set(values)) == 64 and sorted(values) == values
    return np.asarray(values)


class Selection(unittest.TestCase):
    def test_endpoints_match_014_quota_at_every_prefix(self):
        units = inputs(80)
        baseline = History("video", ("time_time",), (42,))
        high, sweep = (EndpointHistory("video", n) for n in TRIALS)
        for i in range(0, len(units), 4):
            for size in (1, 2, 3, 4):
                grid = units[i:i+size]
                scores = temporal_scores(grid, units[i-1] if i else None)
                top = np.argsort(-scores.ravel(), kind="stable")[:64]
                quotas = choose(baseline, grid)//196
                a, b = choose(high, grid), choose(sweep, grid)
                np.testing.assert_array_equal(a, np.sort(top))
                np.testing.assert_array_equal(a//196, quotas)
                np.testing.assert_array_equal(b//196, quotas)
        self.assertEqual(high.quotas, sweep.quotas)
        self.assertIsNone(high.last)
        self.assertEqual(baseline.frame, sweep.frame)

    def test_sweep_cold_start_rotation_and_zero_quota(self):
        # All ties concentrate the 64 slots in the first frame, not 16 per frame.
        grid = np.ones((4, 196, 1), dtype=np.float32)
        high, sweep = (EndpointHistory("video", n) for n in TRIALS)
        np.testing.assert_array_equal(choose(high, grid), np.arange(64))
        first = choose(sweep, grid)
        np.testing.assert_array_equal(first, np.sort(permutation("video", 42, 0)[:64]))
        self.assertEqual(sweep.quotas, [[4, 64, 0, 0, 0]])
        second, third = choose(sweep, grid), choose(sweep, grid)
        self.assertEqual(len(set(first) | set(second) | set(third)), 192)
        fourth = choose(sweep, grid)
        self.assertEqual(len(set(fourth) & set(first)), 60)
        self.assertFalse(set(fourth) & (set(second) | set(third)))
        self.assertEqual((sweep.last == 12).sum(), 64)

    def test_sweep_ignores_high_scoring_coordinates(self):
        scores = np.tile(np.arange(196, dtype=float), (4, 1))
        for n in TRIALS:
            h = EndpointHistory("v", n)
            with patch.object(plan, "temporal_scores", side_effect=[scores, scores[:, ::-1]]):
                left, right = choose(h, inputs(4)), choose(EndpointHistory("v", n), inputs(4))
            self.assertEqual(np.array_equal(left, right), n == 0)
            if n == 0:
                self.assertEqual(len(set(left % 196)), 64)

    def test_previews_do_not_advance_or_change_history(self):
        grid = inputs(20)
        for n in TRIALS:
            preview, plain = EndpointHistory("v", n), EndpointHistory("v", n)
            for start in range(0, 20, 4):
                for length in (1, 2, 3):
                    part = grid[start:start+length]
                    np.testing.assert_array_equal(choose(preview, part), choose(preview, part))
                    self.assertEqual(preview.frame, start)
                    np.testing.assert_array_equal(preview.previous, plain.previous)
                    np.testing.assert_array_equal(preview.last, plain.last)
                part = grid[start:start+4]
                np.testing.assert_array_equal(choose(preview, part), choose(plain, part))

    def test_backend_resets_per_video(self):
        backend = SimpleNamespace()
        backend.reset = lambda name: setattr(backend, "state", SimpleNamespace(keep=3))
        wrapped = execute018.EndpointBackend(backend, 0)
        wrapped.reset("v1")
        choose(wrapped.state.history, inputs(4))
        wrapped.reset("v2")
        self.assertEqual(wrapped.state.history.video, "v2")
        self.assertEqual(wrapped.state.keep, 3)
        self.assertTrue((wrapped.state.history.last == -1).all())

    def test_007_memory_with_previews_recent_frames_and_eviction(self):
        # Supply just the tensor operations used by 007's memory, with synthetic data.
        class Grid(np.ndarray):
            def flatten(self, start, end):
                return self.reshape(-1, self.shape[-1])
            def clone(self):
                return self.copy()
            def cpu(self):
                return self

        torch = SimpleNamespace(Tensor=Grid, cat=lambda seq: np.concatenate(seq).view(Grid),
                                inference_mode=lambda: (lambda fn: fn))
        fake = SimpleNamespace(AutoTokenizer=None, LlavaOnevisionProcessor=None,
                               LlavaOnevisionForConditionalGeneration=None)
        modules = dict(torch=torch, transformers=fake, av=SimpleNamespace(),
                       selection=SimpleNamespace(BUDGET=64, CELLS=196, GROUPS=(), select=None))
        with patch.dict(sys.modules, modules):
            from ours import VisualMemory
            from cues import frame_ids
            states = {n: VisualMemory("video", 3) for n in (64, 32, 0)}
            for n in TRIALS:
                states[n].history = EndpointHistory("video", n)
            units = inputs(271).view(Grid)
            for start, end in ((0, 1), (1, 5), (5, 16), (16, 255), (255, 262), (262, 271)):
                for state in states.values():
                    state.write(units[start:end], units[start:end])
                orig, ref = states[32].read()
                for n in TRIALS:
                    arr, stats = states[n].read()
                    np.testing.assert_array_equal(frame_ids(states[n]), frame_ids(states[32]))
                    self.assertEqual(arr.shape, orig.shape)
                    self.assertEqual(stats["extra_tokens"], ref["extra_tokens"])
                    np.testing.assert_array_equal(arr[-588:], orig[-588:])
            self.assertEqual(states[0].history.quotas, states[64].history.quotas)
            self.assertEqual(ref["base_tokens"], 4096)


class Protocol(unittest.TestCase):
    def test_exact_014_config_and_fresh_clone_checks(self):
        path = HERE.parent/"014-auto8/results/ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010.json"
        original = json.loads(path.read_text(encoding="utf8"))
        config = original["config"]
        roster = {v: [dict(task="OCR", time=1)] for v in config["videos"]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(ovo, "ASSETS", Path(tmp)), \
             patch.object(ovo, "roster", return_value=roster), \
             patch("timing_run.panel", return_value=config["panel_indices"]):
            s = Study("abcd"*10)
            self.assertEqual(tuple(s.arms), (64, 0))
            self.assertEqual(s.reference, original["table"][OURS])
            with patch.object(plan, "require_full", side_effect=[FileNotFoundError(), original["verification"]]), \
                 patch.object(plan, "verify") as verify:
                s.initialize(create=True)
                self.assertEqual(verify.call_args.args[0].root, s.root/"inputs")
                self.assertFalse(s.base.root.exists())
            with patch.object(plan, "require_full", return_value=dict(original["verification"], digest="bad")):
                with self.assertRaises(ValueError):
                    s.initialize()
            with self.assertRaises(ValueError):
                s.make_arm(32)

    def test_refuse_drift_and_allow_repeated_questions(self):
        q = dict.fromkeys(plan.LAYOUT, 1)
        row = dict(questions=[q, q, dict(q, frames=5)], frames=5,
                   quotas=[[1, 64], [4, 8, 8, 48, 0], [5, 64]])
        check_quotas(row)
        same_layout(row, row)
        for bad in (row["quotas"][1:], [[1, 64], [4, 20, 20, 20, 5], [5, 64]]):
            with self.assertRaises(ValueError):
                check_quotas(dict(row, quotas=bad))
        for key in plan.LAYOUT:
            with self.assertRaises(ValueError):
                same_layout(row, dict(row, questions=[dict(q, **{key: 9}), *row["questions"][1:]]))
        s = object.__new__(Study)
        s.base = Mock()
        s.base.path.return_value.is_file.return_value = False
        s.arms = {64: Mock()}
        s.arms[64].read.return_value = row
        s.check_row(0, 0, dict(row, anchors=0, oldest=64))
        with self.assertRaises(ValueError):
            s.check_row(0, 0, dict(row, anchors=0, oldest=64,
                                  quotas=[[1, 64], [4, 8, 9, 47, 0], [5, 64]]))

    def test_never_run_reference_and_skip_finished_videos(self):
        for f in (EndpointHistory, execute018.EndpointBackend, execute018.worker):
            with self.assertRaises(ValueError):
                f(None, 32)
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [dict(index="5", uuid="GPU-test", tier="idle")]
            remaining = {64: [0], 0: [0]}
            arms = {n: SimpleNamespace(root=Path(tmp), missing=lambda m, k=n: remaining[k],
                                      videos=["v"], items={"v": [dict(time=1)]}, panel={0}) for n in TRIALS}
            study = SimpleNamespace(arms=arms, config={"code": "test"})
            def spawn(cmd, **kwargs):
                remaining[int(cmd[-1])].clear()
                return Mock(pid=1, wait=Mock(return_value=0))
            with patch.object(execute018, "candidates", return_value=(jobs, [{"5": {"free": 80000}}]*2)), \
                 patch.object(execute018.subprocess, "Popen", side_effect=spawn) as launch, redirect_stdout(io.StringIO()):
                execute018.dispatch(study)
                execute018.dispatch(study)
                self.assertEqual([c.args[0][-1] for c in launch.call_args_list], ["64", "0"])

    def test_paired_report_and_registration(self):
        # One synthetic video per stratum. Only 64+0 loses RT. Only 0+64 gains BT.
        def questions(rt, bt):
            return [[dict(id=t, task=t, prediction=p, answer="A") for t in tasks]
                    for tasks, p in zip(ovo.TASKS.values(), (rt, bt))]
        groups = {64: questions("B", "B"), 32: questions("A", "B"), 0: questions("A", "A")}
        def scores(group):
            return report018.scores([q for qs in group for q in qs])
        ref = groups[32]
        preds = {q["id"]: q["prediction"] for qs in ref for q in qs}
        timing = dict(mean_visual_tokens=1, mean_added=1, mean_inputs=2, mean_input_tokens=5,
                      max_visual_tokens=1, max_added=1, max_inputs=2, max_input_tokens=5,
                      compression_ms_per_frame=1, write_fps=1, read_ms={"mean": 1}, option_ms_p50=1,
                      option_ms_p95=1, write_s=1, read_after_flush_s=1, prefix_minutes=1,
                      seconds_per_video_minute=2, peak_allocated_bytes=1)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            target = root/"results"/"fixture.json"
            base = Mock(videos=["rt", "bt"], items={"rt": ref[0], "bt": ref[1]})
            base.path.return_value.is_file.return_value = False
            study = SimpleNamespace(base=base, reference=dict(scores=scores(ref), predictions_by_id=preds,
                                                              timing=timing), config={"code": "test"},
                                    name="fixture", verification={}, target=target,
                                    read=lambda n, i: {"questions": groups[n][i]})
            with patch.multiple(report018, NVIDEOS=2, NQUESTIONS=9, REPEATS=20), \
                 patch.object(report018, "stages", return_value=timing), patch.object(report018, "compact", return_value={}):
                result = report018.summarize(study)
            self.assertEqual(result["arms"][64]["adjusted_rt_bt_ci_pp"], [-50, -50])
            self.assertEqual(result["arms"][0]["ci95_pp"]["RT_BT"], [50, 50])
            self.assertEqual(result["arms"][0]["flips"]["all"], dict(gained=3, lost=0))
            self.assertEqual(result["arms"][64]["flips"]["all"], dict(gained=0, lost=6))
            with target.with_suffix(".csv").open(encoding="utf-8-sig") as f:
                self.assertEqual([(r["experiment"], r["anchors"]) for r in csv.DictReader(f)],
                                 [("018", "0"), ("014", "32"), ("018", "64")])
            (root/"doc").mkdir()
            original = "| 018 入口已实现，服务器未运行 | 待验证（018） |\n## 018 test\n"
            for name in ("experiments", "assets"):
                (root/"doc"/(name+".md")).write_text(original, encoding="utf8")
            with patch.multiple(main018, ROOT=root, NVIDEOS=2, NQUESTIONS=9), \
                 patch.object(main018.subprocess, "check_output", return_value=original), \
                 patch.object(main018.subprocess, "run") as run:
                main018.register(study, result, False)
                main018.register(study, result, False)
                run.assert_not_called()
                text = (root/"doc/experiments.md").read_text(encoding="utf8")
                self.assertEqual(text.count("fixture.json"), 1)
                self.assertIn("0.00% / 50.00% / 100.00%", text)
                with self.assertRaises(ValueError):
                    main018.register(study, dict(result, questions=8), True)


if __name__ == "__main__":
    unittest.main()
