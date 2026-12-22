"""Synthetic CPU checks for 019, including the 007 memory and the 014 reporting path."""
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

import execute019
import main019
import plan019 as plan
import report018
import report019
from plan019 import BUDGETS, HERE, OURS, PREFIX, TRIALS, BudgetArm, Study, check_layout, ovo, policy_for
from policies import History, temporal_scores


def inputs(n):
    grid = np.random.default_rng(19).normal(size=(n, 196, 5)).astype("float32")
    return grid / np.linalg.norm(grid, axis=-1, keepdims=True)


def history(b):
    return policy_for(b).History("video", ("time_time",), (42,))


def choose(h, grid):
    values = h.choose(len(grid), None, lambda: grid)[h.groups[0]]
    return np.asarray(values)


class Selection(unittest.TestCase):
    def test_private_budgets_quota_and_014_equivalence(self):
        self.assertEqual(BUDGETS, (16, 32, 64, 128))
        baseline = History("video", ("time_time",), (42,))
        policies = {b: history(b) for b in BUDGETS}
        grid = inputs(40)
        for start in range(0, 40, 4):
            for n in (1, 2, 3, 4):
                unit = grid[start:start+n]
                scores = temporal_scores(unit, grid[start-1] if start else None)
                rank = np.argsort(-scores.ravel(), kind="stable")
                for b, h in policies.items():
                    chosen = choose(h, unit)
                    self.assertEqual(len(chosen), b)
                    self.assertEqual(len(set(chosen)), b)
                    self.assertTrue(set(rank[:b//2]) <= set(chosen))
                    np.testing.assert_array_equal(chosen//196, np.sort(rank[:b]//196))
                    if b == 64:
                        np.testing.assert_array_equal(chosen, choose(baseline, unit))
                    np.testing.assert_array_equal(h.by_frame["time"].sum(axis=1),
                                                  np.full(2, (start+n)//4 * (b//2)))
        self.assertEqual(ovo.OUR_PARAMS["budget"], 64)
        with self.assertRaises(ValueError):
            policy_for(48)

    def test_previews_and_all_ties(self):
        grid = np.ones((4, 196, 1), dtype=np.float32)
        for b in TRIALS:
            h = history(b)
            for size in (1, 2, 3):
                a = choose(h, grid[:size])
                self.assertTrue((a < 196).all())
                self.assertEqual(h.frame, 0)
                self.assertIsNone(h.previous_vision)
                self.assertTrue((h.last[h.groups[0]] == -1).all())
            np.testing.assert_array_equal(choose(h, grid), choose(history(b), grid))
            self.assertEqual(h.by_frame["time"].tolist(), [[b//2, 0, 0, 0]]*2)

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
            units = inputs(271).view(Grid)
            projected = np.arange(271*196).reshape(271, 196, 1).view(Grid)
            for b in TRIALS:
                backend = SimpleNamespace()
                backend.reset = lambda video: setattr(backend, "state", VisualMemory(video, 3))
                wrapper = execute019.BudgetBackend(backend, b)
                wrapper.reset("video")
                previous = 0
                for end in (1, 2, 3, 4, 5, 16, 255, 256, 257, 262, 271):
                    state = wrapper.state
                    state.write(units[previous:end], projected[previous:end])
                    actual, stats = state.read()
                    frames = frame_ids(state)
                    recent = min(3, end) * 196
                    count = len(set(frames))
                    self.assertEqual(stats["base_tokens"], min(64, (end+3)//4)*b)
                    self.assertEqual(stats["visual_tokens"], len(actual))
                    self.assertEqual(len(set(actual[:,0])), len(actual))
                    np.testing.assert_array_equal(actual[-recent:,0], np.arange(end*196-recent, end*196))
                    np.testing.assert_array_equal(frames, actual[:,0]//196)
                    q = dict(stats, id="q", frames=end, nonempty_frames=count, added=count-1,
                             inputs=len(actual)+count-1, input_tokens=len(actual)+count+10)
                    check_layout(q, b)
                    if end <= 3:
                        self.assertEqual(len(actual), 196*end)
                    previous = end
                wrapper.reset("other")
                self.assertEqual(wrapper.state.history.frame, 0)
                self.assertEqual(wrapper.state.history.video, "other")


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
            self.assertEqual(tuple(s.arms), (16, 32, 128))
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
                BudgetArm(s, 64)

    def test_never_run_reference_and_skip_finished_videos(self):
        for f in (execute019.BudgetBackend, execute019.worker):
            with self.assertRaises(ValueError):
                f(None, 64)
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [dict(index="5", uuid="GPU-test", tier="idle")]
            remaining = {n: [0] for n in TRIALS}
            arms = {n: SimpleNamespace(root=Path(tmp), missing=lambda m, k=n: remaining[k],
                                      videos=["v"], items={"v": [dict(time=1)]}, panel={0}) for n in TRIALS}
            study = SimpleNamespace(arms=arms, config={"code": "test"})
            def spawn(cmd, **kwargs):
                remaining[int(cmd[-1])].clear()
                return Mock(pid=1, wait=Mock(return_value=0))
            with patch.object(execute019, "candidates", return_value=(jobs, [{"5": {"free": 80000}}]*2)), \
                 patch.object(execute019.subprocess, "Popen", side_effect=spawn) as launch, redirect_stdout(io.StringIO()):
                execute019.dispatch(study)
                execute019.dispatch(study)
                self.assertEqual([c.args[0][-1] for c in launch.call_args_list], ["16", "32", "128"])

    def test_checkpoint_pairing_and_dedup(self):
        q = dict(id="q", time=9, frames=5, last_pts=8, prefix="a"*64, task="OCR", answer="A",
                 options=["one", "two"], prediction="A", logits=[1, 0], flush_s=.01, response_s=.11,
                 base_tokens=32, extra_tokens=564, visual_tokens=596, nonempty_frames=5,
                 base_positions_sha256="b"*64, added=4, inputs=600, input_tokens=623)
        base = Mock(videos=["v"], items={"v": [q]}, panel={0}, expected=[5],
                    verified={0: dict(digest="abc", prefixes=[{k:q[k] for k in PREFIX}])})
        base.read.return_value = dict(questions=[dict(q, inputs=665, input_tokens=688)])
        s = object.__new__(Study)
        s.base, s.root, s.config = base, Path("fake"), {}
        s.reference = {"predictions_by_id": {"q": "A"}}
        arm = BudgetArm(s, 16)
        arm.verified = base.verified
        row = dict(method=OURS, video="v", run=arm.identity, arm="E", input_digest="abc", decoder="auto8",
                   frames=5, questions=[q], single_readouts=1, compression_s=.01, kv_s=.01,
                   decode_s=.05, write_s=.15, wall_s=.4, gpu="A100", gpu_class="idle", min_free_mib=30000,
                   reserved_panel=True, peak_reserved_bytes=500, peak_bytes=400, budget=16,
                   counts_by_frame=[[2]*4, [2]*4], selection_calls=2)
        s.check_row(16, 0, arm.validate(OURS, 0, row))
        for update in (dict(base_tokens=128), dict(visual_tokens=597), dict(added=2),
                       dict(extra_tokens=580, visual_tokens=612, inputs=616, input_tokens=639),
                       dict(prefix="bad"), dict(prediction="B"), dict(input_tokens=620)):
            with self.assertRaises(ValueError):
                other = dict(row, questions=[dict(q, **update)])
                s.check_row(16, 0, arm.validate(OURS, 0, other))
        for update in (dict(budget=64), dict(selection_calls=1), dict(counts_by_frame=[[0]*4, [4]*4])):
            with self.assertRaises(ValueError):
                s.check_row(16, 0, dict(row, **update))

    def test_report_read_after_flush_and_doubling_steps(self):
        def video(b, i):
            items = []
            for task in list(ovo.TASKS.values())[i]:
                pred = "A" if b >= (32 if i == 0 else 128) else "B"
                items.append(dict(id=task, task=task, answer="A", prediction=pred, time=30,
                                  response_s=.15+b/1000, flush_s=.15, visual_tokens=588+b, added=4,
                                  inputs=592+b, input_tokens=612+b))
            return dict(questions=items, frames=16, compression_s=.1, kv_s=.1, write_s=1.,
                        wall_s=3., decode_s=.2, gpu_index="5", gpu_class="idle", gpu="A100",
                        peak_bytes=400, peak_reserved_bytes=500, min_free_mib=30000, max_outside_mib=0)
        rows = [video(64, i) for i in range(2)]
        qa = [q for row in rows for q in row["questions"]]
        ref = dict(scores=report019.scores(qa), predictions_by_id={q["id"]:q["prediction"] for q in qa},
                   timing=report019.stages(rows), panel=report019.stages(rows[:1]))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            target = root/"results"/"fixture.json"
            base = Mock(videos=["rt", "bt"], items={"rt":rows[0]["questions"], "bt":rows[1]["questions"]},
                        panel={0})
            base.path.return_value.is_file.return_value = False
            s = SimpleNamespace(base=base, reference=ref, config={"code":"test"}, verification={},
                                name="fixture", target=target, read=video)
            with patch.multiple(report019, NVIDEOS=2, NQUESTIONS=9, NFRAMES=32), \
                 patch.object(report018, "NQUESTIONS", 9):
                result = report019.summarize(s)
            self.assertEqual(result["arms"][64]["timing"], ref["timing"])
            self.assertEqual(result["arms"][16]["vs_64"]["lost"], 6)
            self.assertEqual(result["arms"][128]["vs_64"]["gained"], 3)
            self.assertEqual(result["arms"][64]["vs_half"]["rt_bt_pp"], 0)
            self.assertEqual(result["arms"][128]["vs_half"]["rt_bt_pp"], 50)
            self.assertAlmostEqual(result["arms"][64]["vs_half"]["read_ms"], 32)
            self.assertAlmostEqual(result["arms"][16]["timing"]["read_ms"]["mean"], 16)
            with target.with_suffix(".csv").open(encoding="utf-8-sig") as f:
                rows_csv = list(csv.DictReader(f))
                self.assertEqual([(r["experiment"], r["budget"]) for r in rows_csv],
                                 [("019","16"), ("019","32"), ("014","64"), ("019","128")])
                self.assertEqual(rows_csv[0]["delta_vs_half_pp"], "")
            (root/"doc").mkdir()
            original = "| 019 入口已实现，服务器未运行 | 待验证（019） |\n## 019 test\n"
            for name in ("experiments", "assets"):
                (root/"doc"/(name+".md")).write_text(original, encoding="utf8")
            with patch.multiple(main019, ROOT=root, NVIDEOS=2, NQUESTIONS=9), \
                 patch.object(main019.subprocess, "check_output", return_value=original), \
                 patch.object(main019.subprocess, "run") as run:
                main019.register(s, result, False)
                main019.register(s, result, False)
                run.assert_not_called()
                text = (root/"doc/experiments.md").read_text(encoding="utf8")
                self.assertEqual(text.count("fixture.json"), 1)
                self.assertIn("16.00 / 32.00 / 64.00 / 128.00", text)
                with self.assertRaises(ValueError):
                    main019.register(s, dict(result, questions=8), True)


if __name__ == "__main__":
    unittest.main()
