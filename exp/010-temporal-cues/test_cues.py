"""Synthetic validation. No real video, checkpoint, inference, or GPU."""
import importlib
import io
import os
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import design
from cues import GradientHistory, boundaries, changes, frame_ids, gradients, insertion_order
from policies import History
import analysis010
from dispatch import plan, recheck
from execute import arrived
from schedule import plan as eligible_jobs
from stream import replay
from worker import YieldGPU


def inputs(n):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(n, 196, 5)).astype("float32")
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).view(Tensor)


class Tensor(np.ndarray):
    def clone(self):
        return self.copy()

    def cpu(self):
        return self

    def to(self, device):
        return self

    def float(self):
        return self

    def flatten(self, start, stop):
        assert (start, stop) == (0, 1)
        return self.reshape(-1, *self.shape[2:])

    def index_select(self, axis, idx):
        return self.take(idx, axis=axis).view(Tensor)


def tensor(x, device=None):
    return np.array(x).view(Tensor)


def load_model_code():
    torch = SimpleNamespace(Tensor=Tensor, cat=lambda xs, dim=0: np.concatenate(xs, axis=dim).view(Tensor),
                            inference_mode=lambda: lambda fn: fn, tensor=tensor)
    torch.nn = SimpleNamespace(functional=SimpleNamespace(normalize=lambda x, dim: x))
    transformers = SimpleNamespace(AutoTokenizer=None, LlavaOnevisionForConditionalGeneration=None,
                                   LlavaOnevisionProcessor=None)
    with patch.dict(sys.modules, {"torch": torch, "torch.nn": torch.nn, "torch.nn.functional": torch.nn.functional,
                                  "transformers": transformers, "av": SimpleNamespace()}):
        return importlib.import_module("cue_model")


model = load_model_code()


class CueTests(unittest.TestCase):
    def test_luminance(self):
        plain = Image.new("RGB", (224, 224), (20, 20, 20))
        sharp = np.zeros((224, 224), dtype=np.uint8)
        sharp[33:46, 65:78:2] = 255
        score = gradients([plain, Image.fromarray(sharp).convert("RGB")])
        self.assertEqual(score.shape, (2, 196))
        self.assertFalse(score[0].any())
        self.assertEqual(score[1].argmax(), 2*14+4)

    def test_gradient_only_breaks_ties(self):
        x = inputs(4)
        equal = GradientHistory("a")
        equal.push(np.zeros((4, 196), dtype=int))
        ref = History("a", ("time_time",), (42,))
        expected = ref.choose(4, None, lambda: x)["time_time-42"]
        self.assertEqual(equal.choose(4, None, lambda: x)["G"], expected)
        # With identical scores, anchors are the first 32 cells on frame zero.
        x[:] = 0
        x[:, :, 0] = 1
        g = GradientHistory("a")
        g.push(np.tile(np.arange(196), (4, 1)))
        g.last.fill(1)
        g.last[32:39] = -1
        actual = g.choose(4, None, lambda: x)["G"]
        self.assertEqual(actual, list(range(39)) + list(range(171, 196)))

    def test_preview_gradient_state(self):
        x = inputs(8)
        gradients_ = np.random.default_rng(111).integers(0, 10000, size=(8, 196))
        full, split = GradientHistory("x"), GradientHistory("x")
        for i in [0, 4]:
            full.push(gradients_[i:i+4])
            a = full.choose(4, None, lambda: x[i:i+4])
            split.push(gradients_[i:i+2])
            last = split.last.copy()
            split.choose(2, None, lambda: x[i:i+2])
            np.testing.assert_array_equal(last, split.last)
            self.assertEqual(split.frame, i)
            split.push(gradients_[i+2:i+4])
            self.assertEqual(a, split.choose(4, None, lambda: x[i:i+4]))
            self.assertEqual(len(split.pending), 0)

    def test_temporal_layout(self):
        ids = np.array([1,1,2,4,5,5,6,7])
        stamps = {0:.1, 4:8.3, 5:10.22, 6:12.9, 7:14.01}
        lf, tags = boundaries(ids, 8, stamps)
        self.assertEqual(lf, [2,3,4,6,7])
        self.assertEqual(tags, [(0,0),(3,8),(4,10),(6,12),(7,14)])
        tokens, order = insertion_order(4, [(0, [7,8]), (2,[6])])
        self.assertEqual(np.array([1,2,3,4]+tokens)[order].tolist(), [7,8,1,2,6,3,4])
        self.assertEqual(boundaries(np.array([0,0]), 1, {0:0.}) , ([], [(0,0)]))
        with self.assertRaises(ValueError):
            changes([0], [196])

    def test_g_changes_sparse_cells_only(self):
        # With a flat temporal score and a non-flat gradient G should change
        # some historical slots but the three dense frames must match exactly.
        unit = inputs(8)
        unit[:] = 0
        unit[:, :, 0] = 1
        grid = tensor(np.arange(8*196).reshape(8,196,1))
        base = model.VisualMemory("ablation", 3)
        grad = model.VisualMemory("ablation", 3)
        grad.history = GradientHistory("ablation")
        grad.history.push(np.tile(np.arange(196), (8,1)))
        base.write(unit,grid)
        grad.write(unit,grid)
        a, b = base.read()[0], grad.read()[0]
        self.assertEqual(a.shape, b.shape)
        self.assertFalse(np.array_equal(a,b))
        np.testing.assert_array_equal(a[-588:],b[-588:])
        np.testing.assert_array_equal(frame_ids(base), frame_ids(grad))
        self.assertTrue(set(range(32)).issubset(set(b[:,0])))

    def test_shared_replay_with_partial_and_full_windows(self):
        backend = object.__new__(model.ThreeCues)
        backend.monitor = Mock()
        backend.keep = 3
        backend.slot = 0
        backend.lf = [198]
        backend.labels = list(range(5))
        backend.template = "test"
        backend.tokenizer = SimpleNamespace(
            encode=lambda x, **kw: [ord(c) for c in x],
            apply_chat_template=lambda *args, **kwargs: list(design.study.PREFIX_IDS)+[999,7,8])
        # Each grid row contains its original global position so markers and overlaps are observable.
        x = inputs(304)
        grid = tensor(np.arange(304*196).reshape(304,196,1) + 1000)
        batches, calls = [], []

        def pixels(m, frames):
            first = frames[0].getpixel((0,0))[0] + 256*frames[0].getpixel((0,0))[1]
            batches.append(len(frames))
            m.projected = grid[first:first+len(frames)]
            return x[first:first+len(frames)][None]

        backend.model = SimpleNamespace(device="cpu", config=SimpleNamespace(vision_feature_layer=0,
                                        video_token_index=999), get_input_embeddings=lambda: lambda ids: ids[...,None],
                                        vision_tower=lambda v, **kw: SimpleNamespace(hidden_states=[v]),
                                        apply_pooling=lambda x:x, multi_modal_projector=lambda v:backend.model.projected)
        def classify(text, split, visual, count):
            calls.append(visual[:,0].tolist())
            backend.forward_count += 1
            return [0.,1.]
        backend.classify = classify

        def frames():
            for i in range(len(x)):
                image = Image.new("RGB", (20, 20), (i%256,i//256,0))
                yield i*2 + .1, SimpleNamespace(to_image=lambda im=image: im)
        qs = [dict(id=str(i), task="ASI", text="Before?", time=i*2+.1, answer="B", options=["x","y"])
              for i in (0,1,2,3,4,6,6,16,256,287,303)]
        with patch.object(model, "pixels", pixels), patch.object(model,"now", side_effect=iter(range(3000)).__next__):
            row = replay(backend, arrived(backend, frames()), qs, iter(range(10000)).__next__, "video")
        self.assertEqual(sum(batches),len(x))
        self.assertEqual(len(calls),len(qs)*3)
        self.assertFalse(backend.pts)
        self.assertLessEqual(len(backend.times), 68)
        self.assertEqual(backend.changed,0)
        for i, a in enumerate(row["questions"]):
            reads = calls[3*i:3*i+3]
            order = "EFG"[i%3:]+"EFG"[:i%3]
            variants = dict(zip(order, reads))
            base = variants["G"]
            self.assertEqual([v for v in variants["E"] if v>=1000],base)
            self.assertEqual([v for v in variants["F"] if v>=1000],base)
            self.assertEqual(variants["E"].count(198),a["nonempty_frames"]-1)
            self.assertTrue(all(v>=1000 for v in base))
            self.assertLess(base[-1]-1000, a["frames"]*196)
            self.assertLessEqual(max(a["timestamp_labels"]),a["time"])
            self.assertEqual(a["changed_visual"],0)
            self.assertEqual(len(base),a["visual_tokens"])
        self.assertEqual(row["questions"][5]["timestamp_labels"], row["questions"][6]["timestamp_labels"])
        self.assertEqual(len(frame_ids(backend.state)), row["questions"][-1]["visual_tokens"])

    def test_scheduler(self):
        used = [46635,59611,59607,59607,59607,4,4,4]
        snap = {str(i):dict(name="NVIDIA A100-SXM4-80GB",uuid=f"GPU-{i}",index=str(i),
                            used=u,free=81920-u,load=0) for i,u in enumerate(used)}
        with patch.dict(os.environ,{},clear=True), redirect_stdout(io.StringIO()):
            jobs = eligible_jobs(list("56701234"), [snap]*2)
            masked = dict(CUDA_VISIBLE_DEVICES="5,7")
            with patch.dict(os.environ,masked):
                self.assertEqual(len(eligible_jobs(list("56701234"),[snap]*2)),2)
        self.assertEqual(len(plan(jobs,2)),11)
        self.assertEqual(len(plan(jobs,1)),8)
        self.assertEqual([j["index"] for j in plan(jobs,2,True)],list("567"))
        with self.assertRaises(YieldGPU):
            recheck(jobs[3],dict(snap["0"],free=15000),False)
        with self.assertRaises(YieldGPU):
            recheck(jobs[0],dict(snap["5"],used=52000,free=29920),True)
        recheck(jobs[0],dict(snap["5"],used=21000,free=60920,load=94),True)

    def test_individual_paired_effects(self):
        groups, stats = {}, {}
        for arm in "DEFG":
            items = [dict(task=t, answer="B", prediction="B" if arm=="F" and t=="ASI" else "A")
                     for t in design.ovo.EXPECTED]
            groups[arm] = [items]
            stats[arm] = dict(scores=analysis010.scores(items))
        results = analysis010.compare(stats, groups, True)
        self.assertEqual(set(results), {"E-D","F-D","G-D"})
        self.assertEqual(results["F-D"]["flips"]["ASI"]["gained"],1)
        self.assertEqual(results["G-D"]["delta_pp"]["RT_BT"],0)
        self.assertAlmostEqual(results["F-D"]["delta_pp"]["RT_BT"],100/6)
        del groups["D"]
        self.assertNotIn("ci95_pp", analysis010.compare(stats,groups,True)["F-D"])


if __name__ == "__main__":
    unittest.main()
