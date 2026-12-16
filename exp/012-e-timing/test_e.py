"""No checkpoints, model inference, downloads or GPUs required."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from plan012 import BASE_METHOD, ERun, save, study
import main012
import results012
from execute012 import dispatch

try:
    import torch
except ImportError:
    torch = None


class Timing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = self.e = object.__new__(ERun)
        run.root = Path(tmp.name)
        run.target = run.root / "smoke.json"
        run.config, run.identity, run.full = {"readouts": {"E": "test"}}, "id", False
        run.videos, run.panel = ["v"], {0}
        q = dict(id="1", answer="B", task="HLD", time=60., options=["x", "y"])
        run.items = {"v": [q]}
        run.shared = {"predictions_by_id": {"1": {"E": "B"}}}
        run.exp10 = SimpleNamespace(file=lambda i: run.root/"absent")
        a = dict(q, frames=1, last_pts=0., prefix="a"*64, logits=[1., 2.], prediction="B",
                 visual_tokens=196, extra_tokens=132, base_tokens=64, base_positions_sha256="b"*64,
                 nonempty_frames=1, added=0, inputs=196, input_tokens=222, response_s=.3, flush_s=.2)
        self.row = dict(run="id", method=BASE_METHOD, arm="E", video="v", frames=1, single_readouts=1,
                        questions=[a], decode_s=.45, kv_s=.1, compression_s=.1, write_s=.4, wall_s=1.,
                        gpu="fixture", gpu_class="idle", gpu_index="5", min_free_mib=9999, max_outside_mib=100,
                        peak_bytes=51, peak_reserved_bytes=55, reserved_panel=True)

    def test_smoke_and_resume(self):
        run = self.e
        self.assertEqual(run.missing(), [0])
        save(run.file(0), self.row)
        with patch.dict(sys.modules, {"fcntl": Mock(LOCK_EX=2, LOCK_NB=4)}), \
             patch("execute012.candidates") as candidates, redirect_stdout(io.StringIO()):
            dispatch(run)
            candidates.assert_not_called()
            main012.status(run)
            result = results012.summarize(run)
        self.assertEqual(list(result["table"]), ["recent3_e"])
        self.assertEqual(result["reference_010"]["changed"], 0)
        self.assertAlmostEqual(result["timing"]["read_ms"]["mean"], 100.)
        self.assertAlmostEqual(result["timing"]["response_ms"]["mean"], 300.)
        with run.target.with_suffix(".csv").open(encoding="utf-8-sig") as stream:
            data = list(csv.DictReader(stream))
        self.assertEqual(len(data), 1)
        self.assertAlmostEqual(float(data[0]["write_plus_read_s_per_video_minute"]), .5)
        self.assertEqual(data[0]["E_speedup_full_write"], "1.0")
        with self.assertRaises(ValueError):
            main012.register(run, result, True)

    def test_bad_counts_timing_and_prefix(self):
        for key, val in (("arm", "D"), ("single_readouts", 3), ("decode_s", .7), ("run", "other")):
            with self.assertRaises(ValueError):
                self.e.validate(BASE_METHOD, 0, dict(self.row, **{key: val}))
        for key, val in (("added", 1), ("inputs", 195), ("nonempty_frames", 2), ("prediction", "A")):
            item = dict(self.row["questions"][0], **{key: val})
            with self.assertRaises(ValueError):
                self.e.validate(BASE_METHOD, 0, dict(self.row, questions=[item]))
        for key in ("prefix", "base_positions_sha256"):
            item = dict(self.row["questions"][0], **{key: "x"*64})
            with self.assertRaises(ValueError):
                results012.check_inputs([self.row], [dict(self.row, questions=[item])],
                                        results012.PREFIX + results012.MEMORY)

    def test_prediction_changes_are_visible(self):
        self.e.shared["predictions_by_id"]["1"]["E"] = "A"
        with redirect_stdout(io.StringIO()):
            check = results012.check_010(self.e, [self.row], self.row["questions"])
        self.assertEqual(check["changed_ids"], ["1"])
        self.assertFalse(check["paired"])

    def test_ratios_do_not_double_count_refresh(self):
        t = results012.timings([self.row])
        ref = dict(t, compression_ms_per_frame=None, write_s=.8, write_s_per_video_minute=.8,
                   read_after_flush_s=.3, seconds_per_video_minute=2., option_ms_p95=600.)
        r = results012.ratios(t, ref, 1)
        self.assertNotIn("compression_ms_per_frame", r)
        self.assertAlmostEqual(r["read_ms_mean"], 3.)
        self.assertAlmostEqual(r["write_plus_read_s_per_video_minute"], 2.2)
        self.assertAlmostEqual(r["option_ms_p95"], 2.)
        self.assertEqual(results012.ratios(t, dict(ref, gpus=["other"]), 1), {})
        self.assertEqual(results012.ratios(t, dict(ref, frames=2), 1), {})

    @unittest.skipUnless(torch is not None, "Install torch for the equivalence test")
    def test_e_matches_010_visual_sequence_and_has_one_forward(self):
        transformers = SimpleNamespace(AutoTokenizer=None, LlavaOnevisionProcessor=None,
                                       LlavaOnevisionForConditionalGeneration=None)
        with patch.dict(sys.modules, {"transformers": transformers, "av": SimpleNamespace()}):
            import backend012
            from cue_model import ThreeCues
            from cues import boundaries, frame_ids
        e = object.__new__(backend012.TimedE)
        e.labels, e.template, e.lf = [0, 1, 2], "template", [198]
        e.tokenizer = Mock()
        e.tokenizer.apply_chat_template.return_value = list(study.PREFIX_IDS)+[999, 11, 12]
        captured = []
        def forward(inputs_embeds, use_cache):
            self.assertFalse(use_cache)
            captured.append(inputs_embeds)
            return SimpleNamespace(last_hidden_state=inputs_embeds)
        embed = lambda ids: ids.float().unsqueeze(-1).expand(*ids.shape, 4)
        e.model = SimpleNamespace(device="cpu", config=SimpleNamespace(video_token_index=999),
                                  get_input_embeddings=lambda: embed,
                                  language_model=SimpleNamespace(model=forward,
                                      lm_head=lambda x: torch.tensor([[1., 3., 99.]])))
        e.keep = 3
        e.reset("fixture")
        self.assertFalse(hasattr(e, "gradient"))
        g = torch.Generator().manual_seed(42)
        for j, n in enumerate((1, 2, 4, 9, 16), 1):
            unit = torch.nn.functional.normalize(torch.randn(n, 196, 4, generator=g), dim=-1)
            e.state.write(unit, torch.randn(n, 196, 4, generator=g))
            visual, _ = e.state.read()
            starts, _ = boundaries(frame_ids(e.state), e.state.seen, list(range(e.state.seen)))
            expected, count = ThreeCues.mark(e, visual, [(i, e.lf) for i in starts])
            pred = e.answer(dict(id="test", text="?", options=["a", "b"]))
            self.assertEqual(pred, "B")
            self.assertEqual(e.forwards, j)
            self.assertEqual(len(captured), j)
            self.assertEqual(e.stats["added"], count)
            self.assertTrue(torch.equal(captured[-1][0, len(study.PREFIX_IDS):-2], expected))
            self.assertEqual(e.stats["inputs"], len(expected))
            self.assertEqual(e.stats["input_tokens"], len(expected)+len(study.PREFIX_IDS)+2)
        e.reset("new")
        self.assertEqual((e.forwards, e.state.seen), (0, 0))


if __name__ == "__main__":
    unittest.main()
