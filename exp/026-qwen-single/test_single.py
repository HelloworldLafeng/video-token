"""Offline, synthetic checks. Never invoke model/data loaders or GPUs here."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import plan026 as p
import memory026 as mem
import report026 as report
import timing_run
import test_qwen as fake

sys.path.insert(1,str(p.EXP25))
from oracle025 import select


def archive_inputs():
    archive = json.loads(p.REF24.read_bytes())
    ref = archive["table"]["vaster"]
    ids = iter(ref["question_stats"])
    col = ref["video_columns"].index("questions")
    items = {}
    for v,row in zip(archive["config"]["videos"],ref["video_rows"],strict=True):
        qs = []
        for j in range(row[col]):
            key = next(ids)
            prior = ref["question_stats"][key]
            qs.append(dict(id=key,task=prior["task"],time=2.*prior["frames"]-1.,
                           options=list("ABCDE"[:len(prior["logits"])]),answer="A"))
        items[v] = qs
    with patch.object(p.ovo,"roster",return_value=items), \
         patch.object(timing_run,"panel",return_value=archive["config"]["panel_indices"]):
        return p.SingleRun("a"*40)


def synthetic_row(run,i):
    rows = []
    for j,q in enumerate(run.items[run.videos[i]],1):
        old = run.prompts[q["id"]]
        n = old["frames"]
        base = 64*min(64,(n+3)//4)
        dense = min(n,3)*196
        total = base+dense-64
        rows.append(dict(q,frames=n,grids=n,grids_encoded=n,base_tokens=base,dense_tokens=dense,
                         recent_samples=min(n,3),overlap=64,visual_tokens=total,
                         text_tokens=old["text_tokens"],input_tokens=old["text_tokens"]+total,
                         layout_sha256="1"*64,forward=j,prefix="hash",last_pts=2.*(n-1),prediction="A",
                         flush_s=0.125,response_s=0.375,logits=[1.]+[0.]*(len(q["options"])-1)))
    run.verified[i] = dict(digest="d",prefixes=[{k:a[k] for k in p.PREFIX} for a in rows])
    return dict(method=p.METHOD,run=run.identity,video=run.videos[i],frames=run.expected[i],
                decoder=p.DECODER,questions=rows,input_digest="d",gpu="test",gpu_index="0",
                decode_s=1.,write_s=4.,wall_s=6.+0.25*len(rows),kv_s=0.25,compression_s=0.25,
                reserved_panel=i in run.panel,gpu_class="idle",torch="2.4.1+cu121",
                peak_bytes=2**30+i,peak_reserved_bytes=2**31,min_free_mib=30000,max_outside_mib=100)


class TestSingle(unittest.TestCase):
    def test_incremental_vs_025_reference_on_all_boundaries(self):
        run = archive_inputs()
        self.assertEqual(run.config["methods"],["single_vaster"])
        self.assertEqual(run.config["temporal_step"],4)
        total = seen_questions = 0
        with fake.fake_torch():
            for video,frames in zip(run.videos,run.expected,strict=True):
                x,u = fake.visual(np.repeat(np.arange(frames),2))
                center = u[0].mean(axis=0)
                center /= np.linalg.norm(center)+1e-12
                first = (u[0]*center).sum(-1)[None]
                following = (u[1:]*u[:-1]).sum(-1)
                scores = 1-np.concatenate([first,following]).clip(-1,1)
                state = mem.SingleMemory(video)
                start = 0
                for q in run.items[video]:
                    n = run.prompts[q["id"]]["frames"]
                    while start<n:
                        boundary = min(n,(start//16+1)*16)
                        end = min(boundary,start+8)
                        state.append(u[start:end],x[start:end],final=end==boundary)
                        start = end
                    hidden,points,stats = state.read("cpu")
                    keep = select(video,scores[:n],n,1)
                    self.assertEqual(points,keep)
                    np.testing.assert_array_equal(hidden,x[:n].flatten(0,1)[keep])
                    self.assertEqual(stats["layout_sha256"],mem.layout_digest(keep))
                    self.assertEqual(len(state.recent),min(n,3))
                    self.assertLessEqual(len(state.history.older),63)
                    self.assertEqual(state.start,n//4*4)
                    self.assertEqual(0 if state.pending is None else len(state.pending[0]),n%4)
                    seen_questions += 1
                total += state.seen
        self.assertEqual((total,seen_questions),(71688,1468))

    def test_partial_windows_and_ties(self):
        with fake.fake_torch():
            x,u = fake.visual(np.repeat(np.arange(260),2))
            u[:] = 0.
            state = mem.SingleMemory("clip")
            for i in range(260):
                before = state.timestamps.copy()
                state.append(u[i:i+1],x[i:i+1])
                if (i+1)%4:
                    np.testing.assert_array_equal(before,state.timestamps)
                if i in (0,1,2,3,4,253,254,255,256,259):
                    _,pts,a = state.read("cpu")
                    self.assertEqual(pts,select("clip",np.ones((i+1,196)),i+1,1))
                    self.assertEqual(a["base_tokens"],64*min(64,i//4+1))

    def test_positions(self):
        coords = mem.spatial_time(np.array([0,13,14,195,196,392]),7)
        self.assertEqual(coords[0].tolist(),[7,7,7,7,11,15])
        self.assertEqual(coords[1].tolist(),[7,7,8,20,7,7])
        self.assertEqual(coords[2].tolist(),[7,20,7,20,7,7])
        for n in (1,2,3,4,5,256,848):
            self.assertEqual(mem.suffix_start(n,7),8+max(13,4*(n-1)))

    def test_reject_stale_or_misaligned_rows(self):
        run = archive_inputs()
        row = synthetic_row(run,0)
        run.validate(p.METHOD,0,row)
        for update in (dict(method="vaster"),dict(run="different"),dict(peak_bytes=0),dict(wall_s=1.)):
            with self.assertRaises(ValueError):
                run.validate(p.METHOD,0,dict(row,**update))
        for update in (dict(prefix="different"),dict(grids=2),dict(grids_encoded=0),
                       dict(forward=2),dict(overlap=-1),dict(visual_tokens=0),dict(text_tokens=-1),
                       dict(prediction="B"),dict(response_s=0.)):
            bad = [dict(row["questions"][0],**update)]+row["questions"][1:]
            with self.assertRaises(ValueError):
                run.validate(p.METHOD,0,dict(row,questions=bad))

    def test_025_check_is_not_a_scoring_filter(self):
        ref = json.loads(p.REF25.read_bytes())
        qa = []
        for q in ref["records"]:
            x = q["arms"][p.METHOD]
            qa.append(dict(id=q["id"],frames=q["frames"],task=q["task"],prediction=x["prediction"],
                           visual_tokens=x["visual"],layout_sha256=x["layout"],logits=x["logits"]))
        check = report.check_025(qa)
        self.assertEqual((check["checked"],check["max_logit_error"]),(389,0.))
        self.assertFalse(any(check["mismatches"].values()))
        qa[0]["layout_sha256"] = "a"*64
        self.assertEqual(report.check_025(qa)["mismatches"]["layout"],[qa[0]["id"]])

    def test_full_summary_and_csv(self):
        run = archive_inputs()
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            run.target = Path(tmp)/"synthetic.json"
            run.verification = {"digest":"fake"}
            with patch.object(run,"read",side_effect=lambda method,i:run.validate(method,i,synthetic_row(run,i))):
                result = report.summarize(run)
            self.assertEqual(result["check_025"]["checked"],389)
            self.assertEqual(len(result["check_025"]["mismatches"]["layout"]),389)
            item = result["table"][p.METHOD]
            self.assertEqual(len(result["table"]),1)
            self.assertEqual(item["scores"]["RT_BT"],100.)
            self.assertEqual(item["timing"]["projected_tokens"],14050848)
            self.assertEqual(item["timing"]["peak_allocated_bytes"],2**30+511)
            self.assertEqual(item["timing"]["response_ms"]["p95"],375.)
            self.assertEqual(item["timing"]["read_ms"]["mean"],250.)
            self.assertEqual(item["panel"]["videos"],128)
            rows = list(csv.DictReader(io.StringIO(run.target.with_suffix(".csv").read_text(encoding="utf-8-sig"))))
            self.assertEqual(len(rows),1)
            self.assertEqual(float(rows[0]["response_ms"]),375.)
            self.assertEqual(float(rows[0]["EPM"]),100.)


if __name__=="__main__":
    unittest.main()
