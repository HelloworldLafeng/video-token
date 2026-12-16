"""Synthetic tests for scheduling, accounting and the single D forward. No GPU or data."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from timing_run import BASE_METHOD, GIB, TimingRun, panel, study
import metrics
import schedule
from stream import replay
from worker import DecodeTimer, Monitor, YieldGPU, d_backend


def screenshot():
    used = [46635, 59611, 59607, 59607, 59607, 4, 4, 4]
    return {str(i): dict(name="NVIDIA A100-SXM4-80GB", index=str(i), uuid=f"GPU-test-{i}",
                         free=81920-v, used=v, load=0) for i, v in enumerate(used)}


def fixture(seconds=1., length=60.):
    q = dict(id="0", answer="B", task="HLD", time=length, prediction="B",
             frames=1, last_pts=0, prefix="x"*64, base_positions_sha256="s"*64, logits=[0., 1.],
             visual_tokens=196, base_tokens=64, extra_tokens=132, response_s=.3*seconds, flush_s=.2*seconds)
    return dict(questions=[q], frames=1, kv_s=.1*seconds, compression_s=.1*seconds,
                wall_s=seconds, write_s=.4*seconds, decode_s=.45*seconds, peak_bytes=12,
                gpu="mock", peak_reserved_bytes=13, min_free_mib=3048, gpu_class="idle",
                gpu_index="5", arm="D", reserved_panel=True, single_readouts=1,
                method=BASE_METHOD, video="v", run="x")


class Scheduling(unittest.TestCase):
    def jobs(self, snapshots, env=None):
        with patch.dict(os.environ, env or {}, clear=True), redirect_stdout(io.StringIO()):
            return schedule.plan(list("567012345"), snapshots)

    def test_screenshot_and_masks(self):
        g = screenshot()
        jobs = self.jobs([g, g])
        self.assertEqual([j["index"] for j in jobs], list("56701234"))
        self.assertEqual([j["tier"] for j in jobs], ["idle"]*3 + ["shared"]*5)
        masked = self.jobs([g, g], {"CUDA_VISIBLE_DEVICES": "5,7", "NVIDIA_VISIBLE_DEVICES": "GPU-test-7"})
        self.assertEqual([x["index"] for x in masked], ["7"])
        self.assertEqual(self.jobs([g, g], {"CUDA_VISIBLE_DEVICES": ""}), [])

    def test_unsafe_cards_fail_closed(self):
        a, b = screenshot(), screenshot()
        a["6"]["load"] = 60
        a["0"]["free"] = 15*1024
        b["4"]["free"] = 20*1024
        b["7"]["name"] = "different GPU"
        b["1"]["uuid"] = "GPU-unexpected"
        del a["2"]
        self.assertEqual([j["index"] for j in self.jobs([a, b])], ["5", "3"])

    def test_panel_is_independent_of_queue(self):
        videos = [f"v{i}" for i in range(512)]
        items = {v: [dict(task="OCR" if i < 237 else "HLD", time=1000-i)] for i, v in enumerate(videos)}
        selected = set(panel(videos, items))
        self.assertEqual(len(selected), 128)
        self.assertEqual(len([i for i in selected if i < 237]), 59)
        run = SimpleNamespace(panel=selected, videos=videos, items=items)
        shared = schedule.assigned(run, {"tier": "shared"}, True)
        primary = schedule.assigned(run, {"tier": "idle"}, True)
        self.assertEqual(set(shared), set(range(512))-selected)
        self.assertEqual(set(primary[:128]), selected)
        self.assertEqual(len(schedule.assigned(run, {"tier": "shared"}, False)), 512)

    def test_pressure_and_contamination(self):
        cuda = Mock()
        cuda.mem_get_info.side_effect = [(63*GIB, 80*GIB), (55*GIB, 80*GIB), (GIB, 80*GIB)]
        cuda.memory_reserved.return_value = 16*GIB
        monitor = Monitor(cuda, "idle")
        monitor.begin()
        self.assertEqual(monitor.gpu_class, "idle")
        monitor.check()
        self.assertEqual(monitor.gpu_class, "shared")
        with self.assertRaises(YieldGPU):
            monitor.check()

    def test_resume_and_recovery_use_only_missing_work(self):
        g = screenshot()
        jobs = self.jobs([g, g])
        completed = {1}
        created = []
        with tempfile.TemporaryDirectory() as tmp:
            run = SimpleNamespace(root=Path(tmp), config={"code": "fixture"}, panel={0},
                                  videos=["v0", "v1", "v2"],
                                  items={f"v{i}": [dict(time=i+1)] for i in range(3)},
                                  missing=lambda: [i for i in range(3) if i not in completed])

            def child(cmd, env, **kwargs):
                created.append(env["GPU_INDEX"])
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], g[env["GPU_INDEX"]]["uuid"])
                if len(created) == 1:
                    return SimpleNamespace(pid=10, wait=lambda: 75)
                completed.add(2 if len(created) == 2 else 0)
                return SimpleNamespace(pid=11, wait=lambda: 0)

            with patch.dict(sys.modules, {"fcntl": Mock(LOCK_EX=1, LOCK_NB=2)}), \
                    patch.object(schedule, "candidates", return_value=(jobs, [g, g])), \
                    patch.object(schedule.subprocess, "Popen", side_effect=child), redirect_stdout(io.StringIO()):
                schedule.dispatch(run)
                schedule.dispatch(run)
            self.assertEqual(created, ["5", "6", "5"])
            self.assertFalse(run.missing())


class Timing(unittest.TestCase):
    def test_disjoint_clocks(self):
        t = metrics.split_times([fixture()])
        self.assertAlmostEqual(t["read_after_flush_s"], .1)
        self.assertAlmostEqual(t["refresh_ms"]["mean"], 200)
        self.assertAlmostEqual(t["option_ms_p50"], 300)
        self.assertAlmostEqual(sum(t["seconds_per_minute"].values()), 1)
        self.assertAlmostEqual(t["seconds_per_minute"]["conversion_and_other"], .05)
        self.assertEqual(t["kv_stage_ms_per_frame"], 100)
        self.assertEqual(t["compression_ms_per_frame"], 100)

    def test_weighting_and_paired_speed(self):
        rows = [fixture(), fixture(3, 120)]
        self.assertAlmostEqual(metrics.split_times(rows)["seconds_per_video_minute"], 4/3)
        ref = [fixture(2), fixture(6, 120)]
        ci = metrics.intervals(rows, ref)
        np.testing.assert_allclose(ci["seconds_per_video_minute"], [2, 2])
        ref[0]["compression_s"] = ref[1]["compression_s"] = None
        self.assertNotIn("compression_ms_per_frame", metrics.intervals(rows, ref))
        self.assertEqual(metrics.speedups({"gpus": ["GPU A"]}, {"gpus": ["GPU B"]}), {})

    def test_decoder_excludes_consumer(self):
        timer = DecodeTimer()
        with patch("worker.time.perf_counter", side_effect=[0, 1, 100, 102, 200, 203]):
            self.assertEqual(list(timer.samples(iter([10, 20]))), [10, 20])
        self.assertEqual(timer.seconds, 6)

    def test_validate_single_pass(self):
        run = object.__new__(TimingRun)
        run.identity = "x"
        run.videos, run.panel = ["v"], {0}
        run.items = {"v": [dict(id="0", task="HLD", answer="B", time=60., options=["no", "yes"])]}
        row = fixture()
        run.validate(BASE_METHOD, 0, row)
        for key, value in [("arm", "B"), ("single_readouts", 3), ("decode_s", .9)]:
            with self.assertRaises(ValueError):
                run.validate(BASE_METHOD, 0, dict(row, **{key: value}))
        row["questions"][0]["prediction"] = "A"
        with self.assertRaises(ValueError):
            run.validate(BASE_METHOD, 0, row)

    def test_d_inputs_and_one_forward_per_question(self):
        # Import the actual 008 assembly helper with a light stand-in for its model.
        import importlib

        class Tensor(np.ndarray):
            def to(self, device):
                return self

            def float(self):
                return self

        def tensor(x, device=None):
            return np.asarray(x).view(Tensor)

        class Base:
            def reset(self, video):
                self.stats = {}

            def read_stats(self):
                return self.stats

            def write(self, frames):
                self.kv_s = self.compression_s = .1

        torch = SimpleNamespace(tensor=tensor, cat=lambda xs, dim: np.concatenate(xs, axis=dim))
        with patch.dict(sys.modules, {"torch": torch, "transformers": SimpleNamespace(),
                                      "ours": SimpleNamespace(Ours=Base)}):
            readout = importlib.import_module("readout")
            with patch.object(readout.Recent3Readout, "__init__", lambda self: None):
                backend = d_backend(Mock())
        def render(chat, **kwargs):
            self.assertEqual(chat[0]["content"][0]["text"], study.SYSTEM)
            return list(study.PREFIX_IDS) + [999, 12, 21]

        captured = []
        def forward(inputs_embeds, use_cache):
            self.assertFalse(use_cache)
            captured.append(inputs_embeds[0, :, 0].tolist())
            return SimpleNamespace(last_hidden_state=inputs_embeds)

        backend.tokenizer = SimpleNamespace(apply_chat_template=render)
        backend.labels, backend.template = [0, 1], "unused"
        backend.state = SimpleNamespace(read=Mock(return_value=(tensor([[88], [77]]), {})))
        backend.model = SimpleNamespace(
            device="cpu", config=SimpleNamespace(video_token_index=999),
            get_input_embeddings=lambda: lambda ids: ids[:, :, None],
            language_model=SimpleNamespace(model=forward, lm_head=lambda x: tensor([[2., 3.]])))
        q = dict(time=0., task="HLD", answer="B", text="question", options=["x", "y"])
        f = SimpleNamespace(to_image=lambda: SimpleNamespace(convert=lambda mode: 0))
        clock = iter(range(100)).__next__
        row = replay(backend, [(0., f)], [dict(q, id="0"), dict(q, id="1")], clock, "test")
        self.assertEqual(backend.forwards, 2)
        self.assertEqual(captured, [list(study.PREFIX_IDS)+[88, 77, 12, 21]] * 2)
        self.assertEqual([a["prediction"] for a in row["questions"]], ["B", "B"])
        self.assertNotIn("readouts", row["questions"][0])


if __name__ == "__main__":
    unittest.main()
