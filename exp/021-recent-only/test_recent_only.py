"""CPU-only checks with synthetic projections, questions and timestamps."""
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
from itertools import count
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import plan021 as plan
import execute021
import main021
import report018
import report021
from plan021 import HERE, OURS, PREFIX, RECENT, Study, ovo
from execute021 import RecentBackend, RecentState
from cues import frame_ids
from stream import replay


class Grid(np.ndarray):
    def cpu(self):
        return self.copy()

    def flatten(self, start, end):
        assert (start, end) == (0, 1)
        return self.reshape(-1, self.shape[-1])

    def to(self, device):
        return self

    def index_select(self, axis, order):
        return self.take(order, axis=axis)

    def float(self):
        return self.astype(float)


def tensor(a, **kwargs):
    return np.asarray(a).view(Grid)


torch = SimpleNamespace(tensor=tensor, cat=lambda seq, dim=0: tensor(np.concatenate(seq, axis=dim)),
                        inference_mode=lambda: (lambda fn: fn))


def projection(ids):
    return tensor(np.repeat(ids, 196).reshape(-1, 196, 1))


class SyntheticBackend:
    def reset(self, video):
        self.forwards = 0
        self.kv_s = self.compression_s = 0.01

    def write(self, images):
        self.state.write(None, projection(images))

    def answer(self, q):
        assert set(q) == {"id", "text", "options"}
        grid, self.stats = self.state.read()
        frames = frame_ids(self.state)
        np.testing.assert_array_equal(grid[:, 0], frames)
        n = len(grid)//196
        self.forwards += 1
        answer = "A" if n == 2 else "B"
        self.stats.update(nonempty_frames=n, added=n-1, inputs=len(grid)+n-1,
                          input_tokens=len(grid)+n+9, logits=[2, 1] if answer == "A" else [1, 2])
        return answer

    def read_stats(self):
        return self.stats


class Frame:
    def __init__(self, i):
        self.i = i

    def to_image(self):
        return self

    def convert(self, mode):
        return self.i


def synthetic_video(i, qs):
    clock = count()
    backend = RecentBackend(SyntheticBackend(), lambda: next(clock))
    backend.video_index = i
    with patch.dict(sys.modules, {"torch":torch}):
        row = replay(backend, ((float(j), Frame(j)) for j in range(18)), qs, backend.clock, f"v{i}")
    row.update(method=OURS, run="fixture", video=f"v{i}", decoder="auto8", input_digest="digest",
               arm="E", single_readouts=backend.forwards, decode_s=0., gpu="A100", gpu_class="idle",
               reserved_panel=False, peak_reserved_bytes=200, peak_bytes=100)
    return row


def fixture():
    run = object.__new__(Study)
    run.identity = "fixture"
    run.videos, run.items, run.panel = ["v0","v1"], {}, set()
    run.expected, run.verified = [18,18], {}
    run.config = {"code":"fixture"}
    run.verification = {}
    rows = []
    for i, tasks in enumerate(ovo.TASKS.values()):
        times = (0, 1, 1, 2, 15, 17) if i == 0 else (1, 15, 17)
        qs = [dict(id=task, task=task, time=stamp, text="Pick one", options=["x","y"], answer="A")
              for task, stamp in zip(tasks, times, strict=True)]
        run.items[f"v{i}"] = qs
        row = synthetic_video(i, qs)
        rows.append(row)
        run.verified[i] = dict(digest="digest", prefixes=[{k:q[k] for k in PREFIX} for q in row["questions"]])
    run.base = Mock(videos=run.videos, items=run.items)
    run.base.path.return_value.is_file.return_value = False
    reference = [dict(q, prediction="A") for qs in run.items.values() for q in qs]
    run.reference = dict(predictions_by_id={q["id"]: q["prediction"] for q in reference},
                         scores=report021.scores(reference),
                         timing=dict(mean_visual_tokens=800, mean_added=5, mean_inputs=805,
                                     mean_input_tokens=815, read_ms={"mean":101}))
    return run, rows


class RecentOnly(unittest.TestCase):
    def test_no_history_or_padding_across_writes(self):
        with patch.dict(sys.modules, {"torch":torch}):
            state = RecentState()
            prev = 0
            for end in (1, 2, 3, 4, 6, 16, 17, 257, 259):
                state.write(None, projection(range(prev, end)))
                self.assertEqual(len(state.tail), min(3, end))
                for n in RECENT:
                    state.keep = n
                    actual, stats = state.read()
                    np.testing.assert_array_equal(actual[:,0], np.repeat(range(max(0,end-n), end),196))
                    self.assertEqual(stats["base_tokens"], 0)
                    self.assertEqual(state.memory.read(state.partial), ())
                prev = end
            backend = RecentBackend(SyntheticBackend(), None)
            backend.reset("first")
            backend.write([1, 2, 3])
            backend.reset("next")
            self.assertIsNone(backend.state.tail)
            with self.assertRaises(ValueError):
                backend.state.read()

    def test_unmodified_timed_e_readout_uses_only_requested_frames(self):
        # Run the actual 012 answer assembly and 010 LF insertion with a toy LM.
        fake = SimpleNamespace(AutoTokenizer=None, LlavaOnevisionProcessor=None,
                               LlavaOnevisionForConditionalGeneration=None)
        modules = dict(torch=torch, transformers=fake, av=SimpleNamespace(),
                       selection=SimpleNamespace(BUDGET=64, CELLS=196, GROUPS=(), select=None))
        with patch.dict(sys.modules, modules), patch.object(plan.prompt, "split_prompt", return_value=([81],[82])):
            from backend012 import TimedE
            seen = []
            def forward(inputs_embeds, use_cache):
                self.assertFalse(use_cache)
                seen.append(inputs_embeds[0, :, 0].tolist())
                return SimpleNamespace(last_hidden_state=inputs_embeds)
            core = object.__new__(TimedE)
            core.model = SimpleNamespace(device="cpu", config=SimpleNamespace(video_token_index=1),
                language_model=SimpleNamespace(model=forward, lm_head=lambda hidden: tensor([[1, 2]])),
                get_input_embeddings=lambda: lambda ids: ids[...,None])
            core.template, core.tokenizer, core.labels, core.lf, core.keep = "", None, [0,1], [198], 3
            wrapper = RecentBackend(core, count().__next__)
            wrapper.reset("x")
            wrapper.state.write(None, projection(range(6)))
            wrapper.answer(dict(id="q", text="?", options=["a", "b"]))
            self.assertEqual(wrapper.forwards, 3)
            for n, seq in zip(RECENT, seen, strict=True):
                expected = [81]
                for frame in range(6-n,6):
                    if frame != 6-n:
                        expected.append(198)
                    expected.extend([frame]*196)
                self.assertEqual(seq, expected + [82])

    def test_prefix_and_independent_invocations(self):
        s, rows = fixture()
        for i, row in enumerate(rows):
            s.validate(OURS, i, row)
            self.assertEqual(row["single_readouts"], 3*len(row["questions"]))
        qs = rows[0]["questions"]
        self.assertEqual([q["frames"] for q in qs], [1,2,2,3,16,18])
        self.assertEqual([q["order"] for q in qs[:3]], [[3,2,1],[2,1,3],[1,3,2]])
        self.assertEqual(qs[1]["readouts"], qs[2]["readouts"])
        self.assertEqual(qs[-1]["readouts"]["3"]["start_frame"], 15)
        self.assertEqual(qs[-1]["readouts"]["1"]["start_frame"], 17)

    def test_reject_leaks_and_unpaired_records(self):
        s, rows = fixture()
        for wrong in ({"base_tokens":1}, {"start_frame":0}, {"input_tokens":100},
                      {"added":3}, {"visual_tokens":600}, {"prediction":"A"}):
            bad = deepcopy(rows[0])
            bad["questions"][-1]["readouts"]["3"].update(wrong)
            with self.assertRaises(ValueError):
                s.validate(OURS, 0, bad)
        for key,value in [("single_readouts",6),("input_digest","stale"),("run","other")]:
            with self.assertRaises(ValueError):
                s.validate(OURS, 0, dict(rows[0], **{key:value}))
        s.base.path.return_value.is_file.return_value = True
        s.base.read.return_value = dict(questions=[
            {**q, **q["readouts"]["3"], "prediction":"A"} for q in rows[0]["questions"]])
        s.validate(OURS, 0, rows[0])
        s.base.read.return_value["questions"][0]["prefix"] = "wrong"
        with self.assertRaises(ValueError):
            s.validate(OURS, 0, rows[0])

    def test_014_pinned_no_legacy_inference(self):
        original = json.loads((HERE.parent/"014-auto8/results/ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010.json"
                               ).read_text(encoding="utf8"))
        config = original["config"]
        roster = {v: [dict(task="OCR", time=1)] for v in config["videos"]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(ovo, "ASSETS", Path(tmp)), \
             patch.object(ovo, "roster", return_value=roster), \
             patch("timing_run.panel", return_value=config["panel_indices"]):
            s = Study("a"*40)
            self.assertEqual(s.config["budget"], 0)
            self.assertEqual(s.reference, original["table"][OURS])
            with patch.object(plan, "require_full", side_effect=[FileNotFoundError(),original["verification"]]), \
                 patch.object(plan, "verify") as verify:
                s.initialize(create=True)
                self.assertEqual(verify.call_args.args[0].root, s.root/"inputs")
                self.assertFalse(s.base.root.exists())
                self.assertTrue((s.root/"config.json").is_file())
            with patch.object(plan, "require_full", return_value=dict(original["verification"], digest="bad")):
                with self.assertRaises(ValueError):
                    s.initialize()

    def test_shared_dispatch_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [dict(index="5", uuid="GPU-test", tier="idle")]
            remaining = [0]
            run = SimpleNamespace(root=Path(tmp), missing=lambda m: remaining, config={"code":"test"},
                                  videos=["v"], items={"v":[dict(time=1)]}, panel={0})
            def spawn(cmd, **kwargs):
                self.assertEqual(cmd[-2:], ["worker","test"])
                remaining.clear()
                return Mock(pid=1, wait=Mock(return_value=0))
            with patch.object(execute021, "candidates", return_value=(jobs,[{"5":{"free":80000}}]*2)), \
                 patch.object(execute021.subprocess, "Popen", side_effect=spawn) as launch, redirect_stdout(io.StringIO()):
                execute021.dispatch(run)
                execute021.dispatch(run)
                self.assertEqual(launch.call_count, 1)

    def test_paired_scores_timing_and_submission(self):
        s, rows = fixture()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            s.root, s.name, s.target = root/"run", "fixture", root/"results"/"fixture.json"
            for i, row in enumerate(rows):
                ovo.save(s.path(OURS,i), row)
            with patch.multiple(report021, NVIDEOS=2, NQUESTIONS=9, NFRAMES=36), \
                 patch.object(report018, "NQUESTIONS", 9):
                result = report021.summarize(s)
            self.assertEqual(result["shared_run"]["forwards"], 27)
            primary = result["comparisons"]["full014_minus_recent3"]
            self.assertEqual(primary["flips"]["all"], dict(gained=6, lost=0))
            self.assertAlmostEqual(primary["delta_pp"]["RT_BT"], 100*2/3)
            self.assertEqual(result["comparisons"]["recent3_minus_recent2"]["flips"]["all"]["lost"], 5)
            self.assertEqual(result["arms"]["recent1"]["read_ms"]["mean"], 1000)
            with s.target.with_suffix(".csv").open(encoding="utf-8-sig") as f:
                lines = list(csv.DictReader(f))
                self.assertEqual([a["arm"] for a in lines], list(plan.LABELS))
                self.assertEqual([a["sparse_budget"] for a in lines], ["0","0","0","64"])
            (root/"doc").mkdir()
            original = "| 021 入口已实现，服务器未运行 | 待验证（021） |\n## 021 test\n"
            for name in ("experiments", "assets"):
                (root/"doc"/(name+".md")).write_text(original, encoding="utf8")
            with patch.multiple(main021, ROOT=root, NVIDEOS=2, NQUESTIONS=9), \
                 patch.object(main021.subprocess, "check_output", return_value=original), \
                 patch.object(main021.subprocess, "run") as call:
                main021.register(s, result, False)
                main021.register(s, result, False)
                call.assert_not_called()
                text = (root/"doc/experiments.md").read_text(encoding="utf8")
                self.assertEqual(text.count("fixture.json"), 1)
                self.assertIn("已完成三个近期读出", text)
                with self.assertRaises(ValueError):
                    main021.register(s, dict(result, questions=8), True)


if __name__ == "__main__":
    unittest.main()
