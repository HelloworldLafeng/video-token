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

import plan020 as plan
import execute019
import execute020
import main020
import report018
import report020
from plan020 import HERE, OURS, PREFIX, SparseRun, Study, check_sparse, ovo

def inputs(n):
    grid = np.random.default_rng(19).normal(size=(n, 196, 5)).astype("float32")
    return grid / np.linalg.norm(grid, axis=-1, keepdims=True)


class Recent(unittest.TestCase):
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
            def backend():
                obj = SimpleNamespace(keep=3)
                obj.reset = lambda v: setattr(obj, "state", VisualMemory(v, obj.keep))
                return obj
            sparse = execute020.SparseBackend(backend())
            default = execute019.BudgetBackend(backend(), 16)
            for item in (sparse, default):
                item.reset("video")
            prev = 0
            for end in (1, 2, 3, 4, 5, 16, 255, 256, 257, 262, 271):
                for item in (sparse, default):
                    item.state.write(units[prev:end], projected[prev:end])
                actual, stats = sparse.state.read()
                recent, other = default.state.read()
                self.assertEqual(stats["base_positions_sha256"], other["base_positions_sha256"])
                self.assertEqual(stats["extra_tokens"], 0)
                self.assertGreater(len(recent), len(actual))
                self.assertEqual(len(actual), 16*min(64, (end+3)//4))
                self.assertTrue(set(actual[:,0]) <= set(recent[:,0]))
                frames = frame_ids(sparse.state)
                np.testing.assert_array_equal(frames, actual[:,0]//196)
                starts = execute020.sparse_boundaries(sparse.state, len(actual))
                self.assertEqual(len(starts), len(set(frames))-1)
                check_sparse(dict(stats, id="test", frames=end, nonempty_frames=len(starts)+1,
                                  added=len(starts), inputs=len(actual)+len(starts),
                                  input_tokens=len(actual)+len(starts)+10))
                prev = end
            # All ties allocate to frame 0. Do not inject tokens from the final frame.
            sparse.reset("other")
            sparse.state.write(np.ones_like(units[:4]), projected[:4])
            self.assertEqual(execute020.sparse_boundaries(sparse.state, 16), [])
            self.assertEqual(set(frame_ids(sparse.state)), {0})
            self.assertIsNone(sparse.state.recent)

    def test_019_reference_and_020_paths(self):
        report = json.loads(next((HERE.parent/"019-visual-budget/results").glob("*.json")).read_text(encoding="utf8"))
        config = report["config"]
        roster = {v: [dict(task="OCR", time=1)] for v in config["videos"]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(ovo, "ASSETS", Path(tmp)), \
             patch.object(ovo, "roster", return_value=roster), \
             patch("timing_run.panel", return_value=config["panel_indices"]):
            s = Study("abcd"*10)
            self.assertEqual(s.reference, report["arms"]["16"])
            self.assertEqual(s.previous.config["common"]["recent_frames"], 3)
            self.assertEqual(s.run.config["common"]["recent_frames"], 0)
            self.assertEqual(s.run.budget, 16)
            with patch.object(plan, "require_full", side_effect=FileNotFoundError()), \
                 patch.object(plan, "verify", return_value=report["verification"]) as verify:
                s.initialize(create=True)
                self.assertEqual(verify.call_args.args[0].root, s.root/"inputs")
                self.assertFalse(s.previous.root.exists())
                self.assertFalse(s.base.root.exists())
                self.assertTrue((s.run.root/"config.json").is_file())

    def test_sparse_pairing(self):
        q = dict(id="q", time=9, frames=5, last_pts=8, prefix="a"*64, task="OCR", answer="A",
                 options=["one", "two"], prediction="A", logits=[1, 0], flush_s=.01, response_s=.11,
                 base_tokens=32, extra_tokens=0, visual_tokens=32, nonempty_frames=3,
                 base_positions_sha256="b"*64, added=2, inputs=34, input_tokens=57)
        base = Mock(videos=["v"], items={"v": [q]}, panel={0}, expected=[5],
                    verified={0: dict(digest="abc", prefixes=[{k:q[k] for k in PREFIX}])})
        base.read.return_value = dict(questions=[dict(q, inputs=596, input_tokens=619)])
        s = object.__new__(Study)
        s.previous = base
        s.base, s.root, s.config = base, Path("fake"), {}
        s.reference = {"predictions_by_id": {"q": "A"}}
        arm = SparseRun(s, 16)
        arm.verified = base.verified
        row = dict(method=OURS, video="v", run=arm.identity, arm="E", input_digest="abc", decoder="auto8",
                   frames=5, questions=[q], single_readouts=1, compression_s=.01, kv_s=.01,
                   decode_s=.05, write_s=.15, wall_s=.4, gpu="A100", gpu_class="idle", min_free_mib=30000,
                   reserved_panel=True, peak_reserved_bytes=500, peak_bytes=400, budget=16, recent_frames=0,
                   counts_by_frame=[[2]*4, [2]*4], selection_calls=2)
        s.check_row(0, arm.validate(OURS, 0, row))
        for update in (dict(base_tokens=64), dict(visual_tokens=600), dict(extra_tokens=1),
                       dict(added=3), dict(base_positions_sha256="x"*64), dict(prefix="bad"),
                       dict(prediction="B"), dict(input_tokens=58)):
            with self.assertRaises(ValueError):
                other = dict(row, questions=[dict(q, **update)])
                s.check_row(0, arm.validate(OURS, 0, other))
        for update in (dict(budget=64), dict(recent_frames=3), dict(selection_calls=1)):
            with self.assertRaises(ValueError):
                s.check_row(0, dict(row, **update))

    def test_only_one_worker_arm_and_skip_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [dict(index="5", uuid="GPU-test", tier="idle")]
            remaining = [0]
            run = SimpleNamespace(root=Path(tmp), missing=lambda m: remaining,
                                  videos=["v"], items={"v": [dict(time=1)]}, panel={0})
            s = SimpleNamespace(run=run, config={"code": "test"})
            def spawn(cmd, **kwargs):
                self.assertEqual(cmd[-2:], ["worker", "test"])
                remaining.clear()
                return Mock(pid=1, wait=Mock(return_value=0))
            with patch.object(execute020, "candidates", return_value=(jobs, [{"5": {"free": 80000}}]*2)), \
                 patch.object(execute020.subprocess, "Popen", side_effect=spawn) as launch, redirect_stdout(io.StringIO()):
                execute020.dispatch(s)
                execute020.dispatch(s)
                self.assertEqual(launch.call_count, 1)

    def test_gain_is_three_minus_zero(self):
        def video(i, recent):
            items = []
            for task in list(ovo.TASKS.values())[i]:
                pred = "A" if recent == (i == 0) else "B"
                vis = 640 if recent else 64
                items.append(dict(id=task, task=task, prediction=pred, answer="A", time=30,
                                  response_s=.15+(.10 if recent else .04), flush_s=.15,
                                  visual_tokens=vis, added=4, inputs=vis+4, input_tokens=vis+24))
            return dict(questions=items, frames=16, compression_s=.1, kv_s=.1, write_s=1.,
                        wall_s=3., decode_s=.2, gpu_index="5", gpu_class="idle", gpu="A100",
                        peak_bytes=400, peak_reserved_bytes=500, min_free_mib=30000, max_outside_mib=0)
        rows = [video(i, True) for i in range(2)]
        qa = [q for row in rows for q in row["questions"]]
        ref = dict(scores=report020.scores(qa), predictions_by_id={q["id"]:q["prediction"] for q in qa},
                   timing=report020.stages(rows))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            target = root/"results"/"fixture.json"
            base = Mock(videos=["rt", "bt"], items={"rt":rows[0]["questions"], "bt":rows[1]["questions"]})
            base.path.return_value.is_file.return_value = True
            s = SimpleNamespace(base=base, previous=base, reference=ref, config={"code":"test"}, verification={},
                                name="fixture", target=target, read=lambda i: video(i, False))
            with patch.multiple(report020, NVIDEOS=2, NQUESTIONS=9, NFRAMES=32), \
                 patch.object(report018, "NQUESTIONS", 9):
                result = report020.summarize(s)
            delta = result["recent3_minus_sparse"]
            self.assertEqual(delta["RT_pp"], 100)
            self.assertEqual(delta["BT_pp"], -100)
            self.assertEqual(delta["flips"]["all"], dict(gained=6, lost=3))
            self.assertAlmostEqual(delta["read_ms"], 60)
            self.assertEqual(result["checked_019_sparse_positions"], 9)
            with target.with_suffix(".csv").open(encoding="utf-8-sig") as f:
                self.assertEqual([(r["experiment"], r["recent_frames"]) for r in csv.DictReader(f)],
                                 [("020", "0"), ("019", "3")])
            (root/"doc").mkdir()
            original = "| 020 入口已实现，服务器未运行 | 待验证（020） |\n## 020 test\n"
            for name in ("experiments", "assets"):
                (root/"doc"/(name+".md")).write_text(original, encoding="utf8")
            with patch.multiple(main020, ROOT=root, NVIDEOS=2, NQUESTIONS=9), \
                 patch.object(main020.subprocess, "check_output", return_value=original), \
                 patch.object(main020.subprocess, "run") as run:
                main020.register(s, result, False)
                main020.register(s, result, False)
                run.assert_not_called()
                text = (root/"doc/experiments.md").read_text(encoding="utf8")
                self.assertEqual(text.count("fixture.json"), 1)
                self.assertIn("40.00 / 100.00", text)
                with self.assertRaises(ValueError):
                    main020.register(s, dict(result, questions=8), True)


if __name__ == "__main__":
    unittest.main()
