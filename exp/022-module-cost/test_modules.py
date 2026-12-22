"""Synthetic selector and accounting tests. No GPU, models, dataset or real timings."""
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

import plan022 as plan
import execute022
import main022
import profile022 as profile
import report022
from plan022 import HERE, METHODS, METHOD, PREFIX, Study, ovo
from policies import History, temporal_scores
from stream import replay


class Grid(np.ndarray):
    def clone(self):
        return self.copy()

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def float(self):
        return self.astype(np.float32)

    def flatten(self, start, end):
        return self.reshape(-1, self.shape[-1])

    def unsqueeze(self, axis):
        return np.expand_dims(self, axis)

    def mean(self, axis, keepdim=False):
        return np.asarray(self).mean(axis=axis, keepdims=keepdim).view(Grid)


def unit(n, dim=6):
    x = np.random.default_rng(22).normal(size=(n,196,dim)).astype(np.float32)
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).view(Grid)


def cat(arrays, dim=0):
    return np.concatenate(arrays, axis=dim).view(Grid)


class FakeOps:
    prefix = np.zeros((1,3,6), dtype=np.float16)
    torch = SimpleNamespace(cat=cat)

    def __init__(self):
        self.log = []

    def begin(self):
        return 100

    def peak(self, before):
        return 124-before

    def visual(self, raw, prev):
        self.log.append("anchor")
        return temporal_scores(raw, prev), raw, raw[-1].copy() if len(raw)==4 else prev

    def keydiff(self, x):
        self.log.append("keydiff")
        return np.zeros((len(x),196), dtype=np.float32)

    def host(self, x):
        return np.asarray(x)


def fixture(frames=21):
    class Memory(list):
        def read(self, partial):
            return list(self) + ([partial] if partial else [])

    backend = object.__new__(execute022.ModuleReplay)
    backend.ops = FakeOps()
    backend.index, backend.dim = 0, 6
    backend.memory_type = lambda video: Memory()
    data = unit(frames)
    backend.write = lambda batch: backend.ingest(data[batch], data[batch])
    stream = ((float(i), SimpleNamespace(to_image=lambda i=i: SimpleNamespace(convert=lambda mode:i)))
              for i in range(frames))
    stamps = [t for t in (0,0,2,3,4,5,15) if t < frames] + [frames-1]
    questions = [dict(time=t, id=str(i), text="?", task="fixture", answer="A", options=["a","b"])
                 for i,t in enumerate(stamps)]
    record = replay(backend, stream, questions, count().__next__, "fixture")
    assert all(q["prediction"] is None for q in record["questions"])
    return dict(profile=backend.profile.summary(), run="run", video="fixture", gpu="test",
                gpu_index="1", gpu_class="idle", frames=frames, input_digest="same", torch="fixture",
                prefixes=[{k:q[k] for k in PREFIX} for q in record["questions"]],
                position_hashes=backend.hashes)


class Modules(unittest.TestCase):
    def setUp(self):
        timer = patch.object(profile, "perf_counter_ns", side_effect=count(step=1000))
        timer.start()
        self.addCleanup(timer.stop)

    def test_real_006_sweep_and_anchor_equivalence(self):
        baseline = History("test", ("time_time",), (42,))
        x = unit(32)
        obs = profile.Profile(FakeOps(), "test", 1, 6)
        for start in range(0,32,4):
            for n in (1,2,3,4):
                chunk = x[start:start+n]
                ref = baseline.choose(n, None, lambda:chunk)["time_time-42"]
                got = obs.preview(chunk) if n < 4 else obs.complete(chunk, chunk)
                self.assertEqual(got, ref)
                np.testing.assert_array_equal(obs.states["sweep"], baseline.last["time_time-42"])
                np.testing.assert_array_equal(obs.previous, baseline.previous_vision)
        self.assertEqual(obs.coverage["sweep"], [128,128])
        self.assertEqual(obs.windows, 8)
        self.assertEqual(obs.ops.log.count("keydiff"), 8)

    def test_ties_and_all_supplements_preserve_quotas(self):
        scores = np.zeros((4,196), dtype=np.float32)
        ranked = profile.rank(scores)
        self.assertEqual(ranked[2], list(range(32)))
        self.assertEqual(ranked[1].tolist(), [32,0,0,0])
        p = profile.Profile(FakeOps(), "t", 0, 6)
        for method in plan.FILLERS:
            ids, extra = profile.fill(method,p.states[method],"t",0,ranked,unit(4))
            self.assertEqual(len(set(ids)),64)
            self.assertTrue(all(32<=i<196 for i in extra))
        self.assertTrue((p.states["local"].visual.grid == p.states["same"].visual.grid).all())

    def test_last_layer_keys_no_text_and_per_head_cosine(self):
        x = unit(4)
        ops = object.__new__(profile.TorchOps)
        ops.prefix = np.ones((1,3,6),dtype="float32")*1000

        def forward(inputs_embeds, use_cache, return_dict):
            self.assertTrue(use_cache and return_dict)
            keys = inputs_embeds.reshape(1,-1,2,3).transpose(0,2,1,3)
            return SimpleNamespace(past_key_values=[(keys*0,None),(keys,None)])

        def cosine(a, b, dim, eps):
            normalize = lambda x: x / np.maximum(eps, np.linalg.norm(x, axis=dim, keepdims=True))
            return (normalize(a) * normalize(b)).sum(axis=dim)

        ops.lm = SimpleNamespace(model=forward)
        ops.torch = SimpleNamespace(cat=cat, nn=SimpleNamespace(functional=SimpleNamespace(cosine_similarity=cosine)))
        head = np.asarray(x).reshape(-1,2,3)
        expected = -cosine(head,head.mean(0,keepdims=True),-1,1e-8).mean(1)
        np.testing.assert_allclose(ops.keydiff(x).ravel(),expected,atol=1e-5)

    def test_previews_timing_and_size_accounting(self):
        row = fixture()
        data = row["profile"]
        self.assertEqual(data["previews"], [1,3,5,6,21])
        self.assertEqual(data["windows"], 5)
        self.assertEqual(row["position_hashes"][0],row["position_hashes"][1])
        plan.validate_profile(data,21,row["prefixes"])
        stats = report022.stats([row],report022.packed([row]))
        self.assertEqual(stats["sweep"]["history_cpu_bytes"],1568)
        self.assertEqual(stats["sweep"]["history_gpu_bytes"],0)
        self.assertEqual(stats["anchor"]["history_gpu_bytes"],196*6*4)
        self.assertEqual(stats["keydiff"]["history_gpu_bytes"],0)
        self.assertEqual(stats["keydiff"]["fixed_prefix_gpu_bytes"],36)
        self.assertEqual(stats["anchor"]["peak_extra_gpu_bytes"],24)
        self.assertEqual(stats["random"]["history_cpu_bytes"],0)
        self.assertEqual(stats["local"]["history_cpu_bytes"],196*6*4+197)
        self.assertEqual(stats["local"]["to_host_bytes"],4*196*6*4)
        self.assertEqual(stats["anchor"]["to_host_bytes"],4*196*4)
        self.assertEqual(stats["sweep"]["total_ms"],0.001)
        self.assertEqual(stats["same"]["total_ms"],0.002)
        self.assertEqual(stats["anchor"]["total_ms"],0.002)

    def test_rotate_and_probe_off_clock(self):
        obs = profile.Profile(FakeOps(),"x",0,6)
        x = unit(4)
        with patch.object(profile,"trace_cpu",return_value=None):
            for i in range(6):
                obs.complete(x,x)
        self.assertEqual(obs.ops.log[:4], ["anchor","keydiff","keydiff","anchor"])
        self.assertEqual({profile.rotate(plan.FILLERS,i)[0] for i in range(4)},set(plan.FILLERS))
        self.assertEqual(len(obs.measurements["sweep"]),6)
        self.assertTrue(all(v is None for v in obs.host_probe.values()))

    def test_short_video_has_no_timed_window(self):
        short, full = fixture(2), fixture(21)
        plan.validate_profile(short["profile"], 2, short["prefixes"])
        self.assertEqual(short["profile"]["previews"], [1,2])
        rows = [short, full]
        arrays = report022.packed(rows)
        np.testing.assert_array_equal(arrays["video_index"], [1]*5)
        self.assertEqual(report022.stats(rows, arrays)["anchor"]["windows"], 5)
        old = Mock()
        old.read.return_value = dict(video="fixture", questions=[
            dict(id=str(i), base_positions_sha256=digest) for i,digest in enumerate(full["position_hashes"])])
        old.read.return_value["questions"][2]["base_positions_sha256"] = "bad"
        match = report022.compare_layouts(SimpleNamespace(base=old),[full])
        self.assertEqual(match["different_ids"], ["2"])

    def test_reject_corruption(self):
        row = fixture()
        s = object.__new__(Study)
        s.identity, s.expected, s.videos = "run", [21], ["fixture"]
        s.verified = {0:dict(prefixes=row["prefixes"],digest="same")}
        s.validate(METHOD,0,row)
        for field,value in (("run","stale"),("input_digest","bad"),("prefixes",[]),("position_hashes",[])):
            with self.assertRaises(ValueError):
                s.validate(METHOD,0,dict(row,**{field:value}))
        broken = deepcopy(row)
        broken["profile"]["measurements"]["same"][0][-1] = 0
        with self.assertRaises(ValueError):
            s.validate(METHOD,0,broken)

    def test_report_outputs_and_registration(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            row = fixture()
            run = SimpleNamespace(name="fixture", config={"code":"test"}, target=root/"results"/"x.json",
                                  base=Mock(), verification={}, expected=[21], read=lambda m,i:row)
            run.base.read.side_effect = FileNotFoundError()
            with patch.multiple(report022, NVIDEOS=1, NFRAMES=21, NQUESTIONS=8):
                result = report022.summarize(run)
            self.assertEqual(result["layout_014"]["checked_questions"],0)
            self.assertEqual(result["previews"],5)
            with np.load(run.target.with_suffix(".npz"),allow_pickle=False) as z:
                self.assertEqual(z["measures"].shape,(5,6,4))
                np.testing.assert_array_equal(z["methods"],METHODS)
                self.assertEqual(z["coverage"].shape,(1,4))
            with run.target.with_suffix(".csv").open(encoding="utf-8-sig") as f:
                self.assertEqual([r["method"] for r in csv.DictReader(f)],list(METHODS))
            (root/"doc").mkdir()
            original = "| 022 入口已实现，服务器未运行 | 待验证（022） |\n## 022 test\n"
            for name in ("experiments", "assets"):
                (root/"doc"/(name+".md")).write_text(original, encoding="utf8")
            with patch.multiple(main022, ROOT=root, NVIDEOS=1, NFRAMES=21, NQUESTIONS=8), \
                 patch.object(main022.subprocess,"check_output",return_value=original), \
                 patch.object(main022.subprocess,"run") as call:
                main022.register(run,result,False)
                main022.register(run,result,False)
                call.assert_not_called()
                self.assertEqual((root/"doc/experiments.md").read_text(encoding="utf8").count("x.npz"),1)
                with self.assertRaises(ValueError):
                    main022.register(run,dict(result,windows=0),True)

    def test_014_pinned_no_legacy_inference(self):
        original = json.loads((HERE.parent/"014-auto8/results/ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010.json"
                               ).read_text(encoding="utf8"))
        config = original["config"]
        roster = {v: [dict(task="OCR", time=1)] for v in config["videos"]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(ovo, "ASSETS", Path(tmp)), \
             patch.object(ovo, "roster", return_value=roster), \
             patch("timing_run.panel", return_value=config["panel_indices"]):
            s = Study("a"*40)
            self.assertEqual(s.config["budget"], 64)
            self.assertEqual(s.expected_check, original["verification"])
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
            with patch.object(execute022, "candidates", return_value=(jobs,[{"5":{"free":80000}}]*2)), \
                 patch.object(execute022.subprocess, "Popen", side_effect=spawn) as launch, redirect_stdout(io.StringIO()):
                execute022.dispatch(run)
                execute022.dispatch(run)
                self.assertEqual(launch.call_count, 1)

if __name__ == "__main__":
    unittest.main()
