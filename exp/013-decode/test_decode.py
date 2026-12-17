"""Local synthetic tests, no dataset, GPU, or checkpoint required."""
from contextlib import redirect_stdout
from fractions import Fraction
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from bench013 import choose_gpu, environment, launch, run_video
from decode013 import configured, difference, prefixes, run
from main import Run, register
from plan013 import CPU, CPU_AV, GPU_AV, METHODS, RESULT, order, save, select, verify_history
from report013 import compare, summarize
from stream import sample, replay

try:
    import av
except ImportError:
    av = None


def fixture(method="default", delay=1., repeat=0):
    samples = [[0., 32, 32, "f"*64], [2., 32, 32, "b"*64]]
    qs = [dict(id="q", time=2.)]
    hw = method == "nvdec"
    return dict(method=method, repeat=repeat, info=dict(hardware=hw, av=GPU_AV if hw else CPU_AV),
                samples=samples, questions=prefixes(samples, qs), n=2, decode_s=delay, rgb_s=.25)


def record(index, baseline, current):
    return {"reference":fixture(), "trials": [fixture(m, baseline if m == "default" else current, r)
                        for r in range(2) for m in order(index, r, METHODS)]}


class Tests(unittest.TestCase):
    def test_panel(self):
        ref = json.loads(RESULT.read_text(encoding="utf8"))
        indices = select(ref)
        data = [dict(zip(ref["video_columns"], ref["video_rows"][i])) for i in indices]
        self.assertEqual((len(data), sum(r["frames"] for r in data), sum(r["questions"] for r in data)),
                         (16, 2550, 48))
        self.assertEqual(len(set(order(i, 0, METHODS) for i in range(5))), 5)
        self.assertEqual(order(3, 0, METHODS), order(3, 1, METHODS)[::-1])

    def test_prefixes_match_original_replay(self):
        qs = [dict(id=str(i), time=t, task="ASI", options=[], text="", answer="")
              for i,t in enumerate([0., 1.9, 2., 2., 4., 4.1, 6.])]
        frames = [(t, Mock()) for t in [0., 1.9, 2., 2.3, 4.1, 6.]]
        backend = Mock(kv_s=0., compression_s=0.)
        backend.read_stats.return_value = {}
        old = replay(backend, sample(frames,.5), qs, iter(range(100)).__next__, "v")
        result = prefixes([[t] for t,_ in sample(frames,.5)], qs)
        self.assertEqual([q["frames"] for q in result], [1,1,2,2,2,3,4])
        for a,b in zip(result, old["questions"]):
            self.assertTrue(all(a[k]==b[k] for k in ("frames","last_pts","prefix")))

    def test_fail_closed(self):
        for col, value, expected in ((0, 2.001,"PTS"), (1,12,"size"), (3,"white","RGB")):
            b = fixture()
            b["samples"][1][col] = value
            self.assertIn(expected, difference(fixture(), b))
        b = fixture()
        b["questions"][0]["prefix"] = "wrong"
        self.assertIn("prefix", difference(fixture(), b))
        b["samples"].pop()
        self.assertIn("count", difference(fixture(), b))

    def test_ratios_and_coverage(self):
        trials = [record(0, 2., 1.),record(1,10., 2.)]
        good = compare(trials, "auto4")
        self.assertEqual(good["speedups"]["decode_sample"],4.)
        self.assertAlmostEqual(good["speedups"]["decode_to_rgb"],12.5/3.5)
        item = next(t for t in trials[0]["trials"] if t["method"]=="nvdec")
        item["samples"][0][-1] = "different"
        item["mismatch"] = "RGB"
        bad = compare(trials, "nvdec")
        self.assertIsNone(bad["speedups"])
        self.assertEqual(bad["coverage"]["exact"],1)
        self.assertEqual(bad["diagnostic_not_rgb_exact"]["videos"],2)
        item["error"] = "no driver"
        self.assertEqual(compare(trials, "nvdec")["coverage"]["error"],1)
        self.assertFalse(compare(trials, "unavailable")["eligible"])

    def test_gpu_visibility(self):
        gpus = [["5","GPU-a","A100","71000","3","535"],["6","GPU-b","A100","72000","1","535"]]
        self.assertEqual(choose_gpu(gpus, ["5","6"], {})["index"],"6")
        self.assertEqual(choose_gpu(gpus, ["5","6"], {"CUDA_VISIBLE_DEVICES":"5"})["index"],"5")
        self.assertIsNone(choose_gpu(gpus, ["5"], {"CUDA_VISIBLE_DEVICES":"GPU-b"}))
        self.assertIsNone(choose_gpu(gpus, ["5","6"], {"NVIDIA_VISIBLE_DEVICES":"none"}))

    def test_software_fallback_fails_closed(self):
        hw = Mock()
        hw.hwdevices_available.return_value = ["cuda"]
        backend = Mock()
        stream = Mock()
        stream.codec_context.is_hwaccel = False
        cm = Mock()
        cm.__enter__ = Mock(return_value=Mock())
        cm.__exit__ = Mock(return_value=False)
        cm.__enter__.return_value.streams.video = [stream]
        backend.open.return_value = cm
        with patch.dict(sys.modules, {"av.codec.hwaccel":hw}):
            with self.assertRaisesRegex(ValueError, "No hardware context"):
                next(configured(backend, "fixture.mp4", 1., "nvdec", {}))
        hw.HWAccel.assert_called_once_with("cuda", device="0", allow_software_fallback=False)

    def test_missing_gpu_keeps_cpu(self):
        import os
        av_mock = Mock(__version__=CPU_AV, library_versions={})
        with patch.dict(sys.modules, {"av":av_mock}), patch.dict(os.environ, {"NVDEC":"1"}), \
             patch("bench013.gpu_info",side_effect=FileNotFoundError("nvidia-smi")), \
             patch("bench013.install_hw") as install:
            state = environment()
        self.assertIsNone(state["gpu"])
        self.assertIn("nvidia-smi", state["skip"])
        install.assert_not_called()

    def test_baseline_guard_and_history(self):
        entry = dict(index=0, frames=2, video="abc", questions=[dict(id="q",time=2.)])
        with tempfile.TemporaryDirectory() as temp, patch("plan013.ovo.ASSETS",Path(temp)):
            self.assertEqual(verify_history(entry, fixture()), "frame_count_only")
            path = Path(temp)/"runs"/"012"/RESULT.stem/"ours_recent3"/"video-0000.json"
            save(path, dict(arm="E", video="abc", questions=fixture()["questions"]))
            self.assertEqual(verify_history(entry, fixture()), "all_question_prefixes")
            bad = fixture()
            bad["questions"][0]["prefix"] = "bad"
            with self.assertRaises(ValueError):
                verify_history(entry, bad)
            bad = fixture()
            bad["samples"][0][3] = "changed"
            with patch("bench013.invoke", side_effect=[fixture(),bad]):
                with self.assertRaises(ValueError):
                    run_video(entry, 0, None)

    def test_resume_without_gpu(self):
        entry = dict(index=0, frames=2, video="abc", questions=[dict(id="q",time=2.)])
        with tempfile.TemporaryDirectory() as temp, patch("main.RUNS", Path(temp)), \
             patch("plan013.ovo.ASSETS",Path(temp)), patch.dict(sys.modules, {"fcntl":Mock(LOCK_EX=2,LOCK_NB=4)}), \
             patch("bench013.environment",return_value={"gpu":None,"skip":"test"}), \
             patch("bench013.invoke",side_effect=lambda e,m,g: fixture(m)) as decoder, redirect_stdout(io.StringIO()):
            job = Run("abcdef",[entry],"test",False)
            launch(job)
            launch(job)
            self.assertEqual(decoder.call_count,1+2*len(CPU))
            result = summarize(job)
            self.assertEqual(result["fastest_exact"],"default")
            self.assertEqual(result["methods"]["nvdec"]["coverage"]["skipped"],1)
            with self.assertRaises(ValueError):
                register(job,result,True)

    @unittest.skipUnless(av and "libx264" in av.codecs_available, "PyAV with libx264 needed")
    def test_nonzero_pts_gap_and_b_frames(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"test.mp4"
            with av.open(str(path), "w") as out:
                s=out.add_stream("libx264",rate=10)
                s.width,s.height,s.pix_fmt=96,64,"yuv420p"
                for i in range(86):
                    frame=av.VideoFrame.from_image(Image.new("RGB",(96,64),(i*2,20,10)))
                    frame.pts=i+10+(4 if i>=38 else 0)
                    frame.time_base=Fraction(1,10)
                    for packet in s.encode(frame):
                        out.mux(packet)
                for packet in s.encode():
                    out.mux(packet)
            qs=[dict(id=str(i),time=t) for i,t in enumerate([0,1.9999,2,4.,4.2,8.])]
            base=run(av,path,qs,"default")
            self.assertEqual([s[0] for s in base["samples"]],[0.,2.,4.2,6.,8.])
            for name in CPU:
                v=run(av,path,qs,name)
                self.assertIsNone(difference(base,v))
                if name != "default":
                    self.assertEqual(v["info"]["threads"],CPU[name])


if __name__ == "__main__":
    unittest.main()
