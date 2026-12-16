"""CPU fixtures for independent readout, timing, source integrity and safe resumption."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import upstream
from plan011 import FluxRun, METHOD, LABEL, save, study
import main
from results011 import summarize
from stream import replay

try:
    import torch
except ImportError:
    torch = None


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = self.run011 = object.__new__(FluxRun)
        run.config, run.identity, run.full = {}, "fixture", False
        run.root, run.videos, run.panel = Path(tmp.name), ["v"], {0}
        run.target = run.root/"smoke.json"
        q = dict(id="1", options=["X", "Y"], answer="B", time=60., task="ASI")
        run.items = {"v": [q]}
        answer = dict(q, prediction="B", logits=[1., 2.], frames=1, last_pts=0., prefix="x"*64,
                      visual_tokens=196, input_tokens=222, long_tokens=0, mid_tokens=0, short_tokens=196,
                      response_s=.3, flush_s=.2)
        self.row = dict(method=METHOD, video="v", run=run.identity, frames=1, gpu="mock", gpu_index="5",
                        gpu_class="idle", questions=[answer], single_readouts=1, compression_s=.1, kv_s=.1,
                        write_s=.4, decode_s=.45, wall_s=1., min_free_mib=4000, max_outside_mib=512,
                        peak_bytes=10, peak_reserved_bytes=11)

    def test_rejects_wrong_hash_before_import(self):
        for name in upstream.SPEC["sha256"]:
            (self.run011.root/name).write_text("raise AssertionError", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            upstream.load_class(self.run011.root)

    def test_smoke_resume_and_report(self):
        run = self.run011
        self.assertEqual(run.missing(), [0])
        save(run.file(0), self.row)
        self.assertFalse(run.missing())
        with redirect_stdout(io.StringIO()):
            result = summarize(run)
            main.status(run)
        self.assertEqual(result["scores"]["tasks_pct"], {"ASI": 100.})
        self.assertIsNone(result["scores"]["RT_BT"])
        self.assertAlmostEqual(result["timing"]["read_ms"]["mean"], 100.)
        self.assertAlmostEqual(sum(result["timing"]["seconds_per_minute"].values()), 1.)
        self.assertEqual(list(result["table"]), [LABEL])
        with run.target.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(list(csv.DictReader(f))[0]["method"], LABEL)
        with self.assertRaises(ValueError):
            main.register(run, result, True)

    def test_invalid_results(self):
        for key, value in (("run", "other"), ("single_readouts", 2), ("decode_s", .8), ("method", "hermes")):
            with self.assertRaises(ValueError):
                self.run011.validate(METHOD, 0, dict(self.row, **{key: value}))
        for key, value in (("long_tokens", 1), ("short_tokens", 0), ("prediction", "A"), ("logits", [0, float("nan")])):
            q = dict(self.row["questions"][0], **{key: value})
            with self.assertRaises(ValueError):
                self.run011.validate(METHOD, 0, dict(self.row, questions=[q]))

    def test_complete_dispatch_never_loads_model(self):
        from execute011 import dispatch
        save(self.run011.file(0), self.row)
        with patch.dict(sys.modules, {"fcntl": Mock(LOCK_EX=2, LOCK_NB=4)}), patch("execute011.candidates") as candidates:
            dispatch(self.run011)
            candidates.assert_not_called()

    @unittest.skipUnless(torch is not None, "torch required")
    def test_readout_once_no_future_no_write_llm(self):
        with patch.dict(sys.modules, {"transformers": SimpleNamespace()}):
            import backend011
        backend = object.__new__(backend011.FluxBackend)
        backend.labels, backend.template = [0, 1, 2], "template"
        backend.cls = Mock()
        backend.monitor = Mock()
        backend.tokenizer = Mock()
        backend.tokenizer.apply_chat_template.return_value = list(study.PREFIX_IDS)+[999, 11, 12]
        seen = []
        def forward(inputs_embeds, use_cache):
            self.assertFalse(use_cache)
            seen.append(inputs_embeds[0, :, 0].tolist())
            return SimpleNamespace(last_hidden_state=inputs_embeds)

        backend.model = SimpleNamespace(device="cpu", config=SimpleNamespace(video_token_index=999),
                                        get_input_embeddings=lambda: lambda ids: ids[:, :, None],
                                        language_model=SimpleNamespace(model=forward,
                                            lm_head=lambda x: torch.tensor([[1., 3., 99.]])))
        state = Mock()
        state.read.return_value = (torch.tensor([[77], [88]]), {})
        def write(frames):
            self.assertEqual(len(frames), 1)
            self.assertEqual(len(seen), len(writes))
            writes.append(frames[0])
        writes = []
        backend.write = write
        q = dict(id="q", time=0., text="?", options=["a", "b"], task="ASI", answer="B")
        frames = [(t, Mock()) for t in (0., 2.)]
        with patch.object(backend011, "StreamMemory", return_value=state):
            row = replay(backend, frames, [q, dict(q, id="r", time=2.)], iter(range(100)).__next__, "v")
        self.assertEqual(backend.forwards, 2)
        self.assertEqual([a["frames"] for a in row["questions"]], [1, 2])
        self.assertEqual([a["prediction"] for a in row["questions"]], ["B", "B"])
        self.assertEqual(seen, [list(study.PREFIX_IDS)+[77, 88, 11, 12]]*2)
        self.assertEqual(backend.tokenizer.apply_chat_template.call_args.args[0][0]["content"][0]["text"],
                         study.SYSTEM)


if __name__ == "__main__":
    unittest.main()
