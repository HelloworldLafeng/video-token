"""Synthetic sources and timing records only. No models, server videos or hardware."""
from contextlib import redirect_stdout
from fractions import Fraction
import io
import json
import time
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import sys

from plan014 import LABEL, METHODS, OURS, PREFIX, Run, ovo, save
import execute014 as jobs
import main014
import report014
import verify014 as gate
from decode013 import prefixes

try:
    import av
except ImportError:
    av = None


class Checks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "fixture.mp4"
        self.path.write_bytes(b"test")
        run = self.run14 = object.__new__(Run)
        run.verified = {}
        run.identity, run.root, run.videos, run.panel = "fixture", self.root/"run", [self.path.name], {0}
        run.items = {self.path.name: [dict(id="q", time=1., task="HLD", options=["x","y"], answer="A")]}
        run.source = lambda i: self.path
        run.expected = [1]
        self.versions = {"av":"synthetic"}
        self.samples = [[0., 48, 48, "a"*64]]
        self.entry = run.entry(0)

    def check(self, samples):
        ref = dict(samples=self.samples, questions=prefixes(self.samples, self.entry["questions"]), decode_s=1.)
        candidate = dict(ref, samples=samples)
        with patch.object(gate, "measure", side_effect=[ref, candidate]), patch.object(gate, "build", return_value=self.versions), \
             patch.object(gate, "verify_history", return_value="frame_count_only"), patch.object(gate, "auto_frames"):
            gate.check_one(self.path, self.run14.check_path(0), "fixture", self.entry)

    def test_mismatch_never_launches_gpu(self):
        with self.assertRaisesRegex(ValueError, "RGB"):
            self.check([[0.,48,48,"b"*64]])
        self.assertFalse(self.run14.check_path(0).exists())
        self.assertTrue(self.run14.check_path(0).with_suffix(".error").exists())
        with patch.object(main014, "verify", side_effect=ValueError("mismatch")), \
             patch.object(jobs, "dispatch") as dispatch, patch.object(main014, "register") as register:
            with self.assertRaises(ValueError):
                main014.execute(self.run14, "run-submit")
            dispatch.assert_not_called()
            register.assert_not_called()
        with patch.object(jobs, "load_model") as load, patch.object(gate, "build", return_value=self.versions):
            with self.assertRaises(ValueError):
                jobs.worker(self.run14, "rekv")
            load.assert_not_called()

    def test_stale_or_tampered_check_rejected(self):
        self.check(self.samples)
        path = self.run14.check_path(0)
        record = gate.read_check(self.run14, 0, self.versions)
        self.assertEqual(record["frames"], 1)
        with self.assertRaises(ValueError):
            gate.read_check(self.run14, 0, {"av":"different"})
        raw = json.loads(path.read_text())
        raw["samples"][0][3] = "f"*64
        save(path,raw)
        with self.assertRaises(ValueError):
            gate.read_check(self.run14, 0, self.versions)
        self.check(self.samples)
        self.path.write_bytes(b"updated video")
        with self.assertRaises(ValueError):
            gate.read_check(self.run14, 0, self.versions)

    def test_exact_backend_set(self):
        self.assertEqual([LABEL[m] for m in METHODS],
                         ["ReKV", "HERMES", "MuKV", "FluxMem (OneVision port)", "Ours"])
        flux, e, legacy = Mock(), Mock(), Mock()
        with patch.dict(sys.modules, {"backend011":flux, "backend012":e, "adapters":legacy}):
            for method in METHODS:
                jobs.backend_for(method, Mock())
            with self.assertRaises(ValueError):
                jobs.backend_for("ours", Mock())
            e.TimedE.assert_called_once()
            flux.FluxBackend.assert_called_once()
            self.assertEqual([c.args[0] for c in legacy.load.call_args_list], list(METHODS[:3]))

    def test_resume_only_pending_methods(self):
        run = self.run14
        run.config = dict(code="fake")
        run.root.mkdir()
        states = {"hermes": [0], OURS: [0]}
        run.missing = lambda method: states.get(method, [])
        calls = []
        def launch(cmd, **kwargs):
            calls.append(cmd[-1])
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-abc")
            states[cmd[-1]] = []
            return Mock(pid=2, wait=Mock(return_value=0))
        candidate = dict(index="6", tier="idle", uuid="GPU-abc")
        with patch.object(jobs, "require_full"), redirect_stdout(io.StringIO()), \
             patch.object(jobs, "candidates", return_value=([candidate],[{"6":{"free":80000}}]*2)), \
             patch.object(jobs.subprocess,"Popen",side_effect=launch):
            jobs.dispatch(run)
        self.assertEqual(calls, ["hermes", OURS])

    def test_disjoint_stages_and_unsupported_compression(self):
        q = dict(self.run14.items[self.path.name][0], prediction="A", last_pts=0., frames=1,
                 prefix="0"*64, response_s=.3, flush_s=.2)
        row = dict(questions=[q], video=self.path.name, frames=1, write_s=.4, decode_s=.45, wall_s=1.,
                   kv_s=.1, compression_s=None, peak_bytes=12, peak_reserved_bytes=13, gpu="mock",
                   gpu_index="5", gpu_class="idle", min_free_mib=4096, reserved_panel=True, method="rekv",
                   run="fixture", input_digest="abc", decoder="auto8")
        self.run14.verified[0] = dict(digest="abc", prefixes=[{k:q[k] for k in PREFIX}])
        self.run14.validate("rekv",0,row)
        t = report014.stages([row])
        self.assertAlmostEqual(t["read_ms"]["mean"],100.)
        self.assertAlmostEqual(t["response_ms"]["mean"],300.)
        self.assertAlmostEqual(sum(t["seconds_per_minute"].values()),60.)
        self.assertIsNone(t["compression_ms_per_frame"])
        self.assertAlmostEqual(report014.costs(t,1)["write_plus_read_s_per_video_minute"],30.)
        for k, v in (("decoder","default"),("decode_s",.8),("input_digest","wrong")):
            with self.assertRaises(ValueError):
                self.run14.validate("rekv",0,dict(row, **{k:v}))
        q["prefix"] = "9"*64
        with self.assertRaisesRegex(ValueError, "PTS"):
            self.run14.validate("rekv",0,row)

    @unittest.skipUnless(av and "libx264" in av.codecs_available, "PyAV with libx264 required")
    def test_real_decode_with_pts_gap(self):
        from PIL import Image
        with av.open(str(self.path), "w") as out:
            s = out.add_stream("libx264",rate=10)
            s.width,s.height,s.pix_fmt = 96,64,"yuv420p"
            for i in range(86):
                frame = av.VideoFrame.from_image(Image.new("RGB",(96,64),(2*i,20,10)))
                frame.pts,frame.time_base = i+10+(4 if i>=38 else 0),Fraction(1,10)
                for packet in s.encode(frame):
                    out.mux(packet)
            for packet in s.encode():
                out.mux(packet)
        qs = [dict(id=str(i),time=x) for i,x in enumerate([0,1.9999,2,4.,4.2,8.])]
        self.run14.items[self.path.name] = qs
        self.run14.expected = [5]
        with patch.object(gate,"CPU_AV",av.__version__), patch.object(ovo,"ASSETS",self.root):
            gate.check_one(self.path,self.run14.check_path(0),"fixture",self.run14.entry(0))
            current = gate.read_check(self.run14,0,gate.build())
            self.assertEqual([q["frames"] for q in current["prefixes"]],[1,1,2,2,3,5])
            self.assertEqual(current["info"]["threads"],8)
            info = {}
            self.assertEqual([t for t,_ in gate.auto_frames(self.path,8.,info)],[0.,2.,4.2,6.,8.])
            self.assertEqual(info,current["info"])
            # Exercise the timed replay on the same H.264 input, without loading a GPU or model.
            self.run14.verified[0] = current
            self.run14.items[self.path.name] = [dict(q, task="ASI", answer="A", options=["a","b"], text="?")
                                                for q in qs]
            monitor = Mock(gpu_class="idle", min_free=4096, max_external=0)
            cuda = Mock()
            cuda.max_memory_allocated.return_value = 12
            cuda.max_memory_reserved.return_value = 14
            cuda.get_device_name.return_value = "test"
            backend = Mock(kv_s=1e-10, compression_s=None)
            backend.answer.return_value = "A"
            backend.read_stats.return_value = {}
            with patch.dict(sys.modules, {"torch":Mock(cuda=cuda, __version__="test"),
                                          "adapters":Mock(now=time.perf_counter)}):
                row = jobs.measure(self.run14, "rekv", 0, {"index":"5"}, backend, monitor)
            self.assertEqual(row["frames"], 5)
            self.assertGreater(row["decode_s"], 0)
            self.assertEqual(backend.answer.call_count, len(qs))


if __name__ == "__main__":
    unittest.main()
