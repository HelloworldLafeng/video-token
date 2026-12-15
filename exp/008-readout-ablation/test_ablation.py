"""No GPU, network, model or video. Run with python -m unittest discover -s exp/008-readout-ablation."""
from contextlib import redirect_stdout
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import study
from study import BASE_METHOD, PREFIX_IDS, VARIANTS, ovo, save
from summary import baseline, comparisons, diagnostics, scores, summarize


class Tensor(np.ndarray):
    def float(self):
        return self

    def to(self, device):
        return self


def tensor(x, device=None):
    return np.asarray(x).view(Tensor)


class Tokenizer:
    def apply_chat_template(self, chat, **kwargs):
        if len(chat) == 2:
            assert chat[0] == {"role": "system", "content": [{"type": "text", "text": study.SYSTEM}]}
        assert chat[-1]["role"] == "user"
        assert chat[-1]["content"][0] == {"type": "video"}
        return list(PREFIX_IDS if len(chat) == 2 else PREFIX_IDS[-3:]) + [999, 13, 42]


class Tests(unittest.TestCase):
    def test_three_forwards_one_visual_read(self):
        torch = SimpleNamespace(tensor=tensor, cat=lambda xs, dim: np.concatenate(xs, axis=dim))
        with patch.dict(sys.modules, {"torch": torch, "transformers": SimpleNamespace(),
                                     "ours": SimpleNamespace(Ours=object)}):
            readout = importlib.import_module("readout")
        backend = object.__new__(readout.Recent3Readout)
        backend.tokenizer, backend.template, backend.labels = Tokenizer(), "unused", list(range(5))
        backend.state = SimpleNamespace(read=Mock(return_value=(tensor([[79], [81]]), {})))
        captured = []

        def forward(inputs_embeds, use_cache):
            self.assertFalse(use_cache)
            captured.append(inputs_embeds[0, :, 0].tolist())
            return SimpleNamespace(last_hidden_state=inputs_embeds)

        backend.model = SimpleNamespace(
            device="cpu", config=SimpleNamespace(video_token_index=999),
            get_input_embeddings=lambda: lambda ids: ids[:, :, None],
            image_newline=SimpleNamespace(view=lambda *shape: np.array([-2]).reshape(shape)),
            language_model=SimpleNamespace(model=forward, lm_head=lambda x: tensor([[1., 2., 3., 4., 5.]])))
        self.assertEqual(backend.answer(dict(text="question", options=list("12345"))), "E")
        backend.state.read.assert_called_once_with()
        self.assertEqual(captured, [list(PREFIX_IDS) + [79, 81, -2, 13, 42],
                                    list(PREFIX_IDS[-3:]) + [79, 81, 13, 42],
                                    list(PREFIX_IDS) + [79, 81, 13, 42]])
        self.assertEqual(set(backend.stats["readouts"]), set("BCD"))
        self.assertEqual(backend.stats["readouts"]["C"]["logits"], [1, 2, 3, 4, 5])

    def test_choice_and_guardrails(self):
        self.assertEqual(study.choice("AB", [0, 0]), "A")
        with self.assertRaises(ValueError):
            study.choice("AB", [1])
        with self.assertRaises(ValueError):
            study.choice("AB", [1, float("nan")])
        with self.assertRaises(ValueError):
            study.split_prompt(Tokenizer(), None, 998, "q", None)

    def test_single_pass_results_and_reuse(self):
        q = dict(id="3", text="?", time=6., options=["X", "Y"], answer="B", task="HLD")
        with tempfile.TemporaryDirectory() as folder, patch.object(ovo, "ASSETS", Path(folder)), \
                patch.object(ovo, "roster", return_value={"a": [q]}), \
                patch.object(study, "BASE_RESULT", Path(folder) / "reference.json"):
            previous = ovo.Run(study.BASE_CODE, .5, None)
            save(study.BASE_RESULT, dict(config=previous.config))
            run = study.Study("test", 1)
            run.initialize(True)
            self.assertNotEqual(run.root, run.old.root)
            self.assertNotEqual(run.identity, run.old.identity)
            question = dict(id="3", time=6., answer="B", task="HLD", last_pts=6., frames=4,
                            base_positions_sha256="a"*64, prefix="e"*64, visual_tokens=604,
                            base_tokens=64, extra_tokens=540, prediction="A", flush_s=0., response_s=1.)
            row = dict(run=run.old.identity, video="a", method=BASE_METHOD, questions=[question],
                       frames=4, gpu="synthetic", peak_bytes=10, kv_s=1, compression_s=.5, write_s=2, wall_s=4)
            run.old.initialize(True)
            old_path = run.old.path(BASE_METHOD, 0)
            save(old_path, row)
            original = old_path.read_bytes()
            row["run"] = run.identity
            question.update(prediction="B", readouts={k: dict(logits=[1, 2], prediction="B") for k in VARIANTS})
            save(run.file(0), run.validate(BASE_METHOD, 0, row))
            with redirect_stdout(io.StringIO()):
                result = summarize(run)
                self.assertEqual(result["comparisons"]["D-A"]["flips"]["HLD"]["gained"], 1)
                self.assertEqual(result["arms"]["D"]["hld_margin_mean"], 1.)
                self.assertEqual(old_path.read_bytes(), original)
                question["prefix"] = "d"*64
                self.assertIsNone(baseline(run, [row])[0])
                old_path.unlink()
                self.assertIsNone(baseline(run, [row])[0])
            question["readouts"]["B"]["prediction"] = "A"
            with self.assertRaisesRegex(ValueError, "logit mismatch"):
                run.validate(BASE_METHOD, 0, row)

    def test_effects_and_missing_a(self):
        groups, stats = {}, {}
        for arm in "ABCD":
            rows = [dict(task=t, prediction="A" if arm in "BD" or t != "HLD" else "B", answer="A")
                    for t in ovo.EXPECTED]
            groups[arm] = [rows]
            stats[arm] = dict(scores=scores(rows), **diagnostics(rows))
        paired = comparisons(stats, groups, full=True)
        self.assertEqual(paired["B-A"]["hld_bonferroni_ci_pp"], [100, 100])
        self.assertEqual(paired["D-C"]["delta_pp"]["HLD"], 100)
        self.assertEqual(paired["D-B"]["delta_pp"]["HLD"], 0)
        self.assertEqual(paired["D-C-B+A"]["ci95_pp"]["HLD"], [0, 0])
        del groups["A"]
        unpaired = comparisons(stats, groups, full=True)
        self.assertNotIn("ci95_pp", unpaired["B-A"])
        self.assertNotIn("flips", unpaired["D-A"])
        self.assertEqual(unpaired["D-C"]["ci95_pp"]["HLD"], [100, 100])


if __name__ == "__main__":
    unittest.main()
