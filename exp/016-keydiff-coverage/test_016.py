"""Synthetic checks only. No model weights or evaluation videos required."""
from contextlib import redirect_stdout
import csv
import io
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import analysis016 as report
import launch016
import main016
from plan016 import CELLS, GROUPS, SEEDS, Run, save
from selection016 import Trace, keydiff, load_counts, validate_trace, write_trace
import worker016

try:
    import torch
except ImportError:
    torch = None


def scores(n=4):
    return np.tile(np.r_[np.full(8,2),np.ones(8),np.zeros(CELLS-16)],n)


def question(end, **kw):
    q = dict(id=str(end),task="test",time=(end-1)*.5,frames="recent",answer="B",options=["x","y"])
    return dict(q,**kw)


def fake_result(video, n=16):
    trace = Trace(video)
    for _ in range(n//4):
        trace.select(scores())
    if n%4:
        trace.select(scores(n%4))
    arrays = trace.arrays(np.arange(n)*.5)
    q = question(n)
    pred = {g:("A" if g in ("fresh-42","oldest-42") else "B") for g in GROUPS}
    row = dict(q,seen=n,last_pts=q["time"],window_ends=arrays["ends"].tolist(),predictions=pred)
    record = dict(questions=[row],frames=n,blocks=n//16,video=video,forwards=10,gpu="test")
    return q,record,arrays


class Checks(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "CPU torch required")
    def test_raw_center_per_head_before_averaging(self):
        k = torch.randn(4,196,7,generator=torch.Generator().manual_seed(42))
        k[:,0,:] *= 100
        raw = k.numpy().astype("float64")
        anchor = raw.mean(1,keepdims=True)
        unit = lambda u:u/np.linalg.norm(u,axis=-1,keepdims=True)
        expected = -(unit(raw)*unit(anchor)).sum(-1).mean(0)
        np.testing.assert_allclose(keydiff(k).numpy(),expected,atol=1e-6)
        self.assertGreater(np.max(abs(expected+(unit(raw)*unit(unit(raw).mean(1,keepdims=True))).sum(-1).mean(0))),.1)
        self.assertTrue(torch.equal(keydiff(torch.zeros_like(k)),torch.zeros(196)))

    @unittest.skipUnless(torch is not None, "CPU torch required")
    def test_encoder_excludes_text_and_uses_last_layer(self):
        n=2
        k = torch.randn(1,4,3+n*196,6,generator=torch.Generator().manual_seed(3))
        k[:,:,:3,:] *= 10000
        reader = Mock()
        reader.prefix_embed = torch.zeros(1,3,1)
        reader.model.apply_pooling.return_value = torch.arange(n*196).reshape(n,196,1).float()
        reader.lm.model.return_value = SimpleNamespace(past_key_values=[(k*0,None),(k,None)])
        trace = Trace("video")
        w=worker016.encode(reader,[None]*n,trace)
        expected=np.argsort(-keydiff(k[0,:,3:]).numpy(),kind="stable")[:64]
        np.testing.assert_array_equal(w.embeddings[w.positions["top64"]].flatten().numpy(),np.sort(expected))
        reader.lm.model.assert_called_once()
        self.assertEqual(len(w.positions),10)

    def test_quota_history_and_overlapping_anchors(self):
        t = Trace("v")
        for i in range(4):
            selected=t.select(scores())
            for positions in selected.values():
                self.assertEqual(len(positions),64)
                self.assertEqual(positions,sorted(set(positions)))
                np.testing.assert_array_equal(np.bincount(np.array(positions)//196),[16]*4)
            self.assertEqual(selected["top64"],[196*f+c for f in range(4) for c in range(16)])
        counts = t.arrays(np.arange(16)*.5)["block_counts"]
        totals = report.cell_totals(counts).sum(axis=(2,3))
        np.testing.assert_array_equal(totals[0],[8,8,16,8,128,128])
        for seed in SEEDS:
            self.assertEqual(totals[GROUPS.index(f"fixed-{seed}"),1],8)
            self.assertEqual(totals[GROUPS.index(f"oldest-{seed}"),1],128)
        # The same cell can be an anchor in another frame.
        fake=counts.copy()
        fake[:,1]=fake[:,0]
        np.testing.assert_array_equal(report.cell_totals(fake)[0].sum(axis=(1,2)),[8,8,8,0,128,128])

    def test_partial_previews_do_not_change_coverage_or_history(self):
        preview, continuous = Trace("v"),Trace("v")
        rng=np.random.default_rng(21)
        for _ in range(4):
            for n in (1,2,3):
                preview.select(rng.normal(size=n*CELLS))
            x=rng.normal(size=4*CELLS)
            self.assertEqual(preview.select(x),continuous.select(x))
        old = continuous.arrays(np.arange(16)*.5)
        preview.select(scores(2))
        new = preview.arrays(np.arange(18)*.5)
        np.testing.assert_array_equal(new["block_counts"],old["block_counts"])
        self.assertEqual(preview.history.frame,16)
        with self.assertRaises(ValueError):
            preview.select(scores(2))

    def test_question_boundaries_and_no_duplicate_top64(self):
        calls=[]
        def fake_encode(reader,frames,trace):
            calls.append(len(frames))
            trace.select(scores(len(frames)))
            return SimpleNamespace(end=trace.ends[-1])
        reader=Mock()
        reader.answer.return_value="B"
        memory=Mock()
        memory.read.side_effect=lambda partial: [partial] if partial else [SimpleNamespace(end=4)]
        qs=[question(1),question(1,id="same"),question(3),question(4)]
        with patch.object(worker016,"encode",side_effect=fake_encode):
            row,arrays=worker016.evaluate(reader,"v",qs,[(i*.5,Mock()) for i in range(7)],memory)
        self.assertEqual(calls,[1,3,4])
        self.assertEqual(reader.answer.call_count,40)
        self.assertEqual([q["seen"] for q in row["questions"]],[1,1,3,4])
        self.assertEqual(validate_trace(row,arrays).shape,(0,11,14,14))

    def test_corruption_and_bad_window(self):
        _,record,arrays=fake_result("v",19)
        validate_trace(record,arrays)
        arrays["choices"][0,2,0]=arrays["choices"][0,0,0]
        with self.assertRaises(ValueError):
            validate_trace(record,arrays)
        with self.assertRaises(ValueError):
            Trace("v").select(np.full(CELLS,np.nan))

    def test_summary_and_reusable_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            run=object.__new__(Run)
            run.out=Path(td)
            run.full=False
            run.config=dict(bootstrap_seed=42,bootstrap_replicates=100)
            run.result=run.out/"smoke.json"
            run.videos=["v1/clip","v2/clip"]
            run.items={}
            run.identity="id"
            for v,n in zip(run.videos,(16,33)):
                q,record,arrays=fake_result(v,n)
                run.items[v]=[q]
                path=run.trace_path(v)
                record.update(run=run.identity,trace=path.name,sha256=write_trace(path,arrays))
                save(run.path(v),record)
            with redirect_stdout(io.StringIO()):
                summary=report.summarize(run)
                main016.status(run)
            self.assertEqual(summary["blocks"],3)
            self.assertAlmostEqual(summary["points"]["fresh"]["accuracy_pct"],200/3)
            self.assertAlmostEqual(summary["paired"]["fresh-top64"]["delta_pp"],-100/3)
            self.assertEqual(summary["points"]["top64"]["supplement_coverage"],8.)
            self.assertEqual(summary["points"]["oldest"]["supplement_coverage"],128.)
            self.assertFalse(summary["by_seed"]["top64"])
            _,points,maps,archive=report.outputs(run)
            with points.open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))),4)
            with maps.open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),13*196)
            for m,values in summary["points"].items():
                selected=[r for r in rows if r["method"]==m and r["seed"]=="mean"]
                self.assertAlmostEqual(sum(float(r["p_supplement"]) for r in selected),values["supplement_coverage"])
                self.assertAlmostEqual(sum(float(r["per_frame_supplement"]) for r in selected),8.)
            with np.load(archive,allow_pickle=False) as z:
                self.assertEqual(z["cells"].shape,(2,10,6,14,14))
                self.assertEqual(z["correct"].shape,(2,10))
            with self.assertRaises(ValueError):
                main016.register(run,summary,True)
            path.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                load_counts(path,record)

    def test_empty_blocks_and_resume(self):
        _,record,arrays=fake_result("v",3)
        cells=report.cell_totals(validate_trace(record,arrays))
        job=SimpleNamespace(config=dict(bootstrap_seed=42,bootstrap_replicates=10))
        p,_,maps,_,_=report.combine([record],cells[None],job)
        self.assertIsNone(p["top64"]["supplement_coverage"])
        self.assertEqual(list(report.heatmap_rows(maps,p)),[])
        with patch.object(launch016,"candidates") as plan:
            launch016.dispatch(SimpleNamespace(pending=lambda:[]))
            plan.assert_not_called()

    def test_device_mask(self):
        dev={"5":("GPU-123",55000,0),"6":("GPU-234",55000,0),"7":("GPU-345",70000,95)}
        with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"5,7"},clear=True):
            self.assertTrue(launch016.eligible("5",dev))
            self.assertFalse(launch016.eligible("6",dev))
            self.assertFalse(launch016.eligible("7",dev))


if __name__=="__main__":
    unittest.main()
