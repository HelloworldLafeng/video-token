"""CPU-only tests with artificial scores, keys, image grids and answers."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import plan017 as plan
from plan017 import CELLS, GROUPS, SEEDS, Run, previous, save
from plan016 import PositionHistory
from selection016 import keydiff, write_trace
from selector017 import Selector, fresh, lm_scores, rank, visual_scores
from worker017 import evaluate
from trace017 import load_trace, overlap, validate_trace
from analysis017 import outputs, summarize, window_rows
from main017 import register


class Reader:
    size = (28,28)
    resample = Image.Resampling.BICUBIC
    prefix_embed = torch.ones(1,3,6)*1000
    model = SimpleNamespace(apply_pooling=lambda x:x,multi_modal_projector=lambda x:x)

    def __init__(self):
        self.lm = SimpleNamespace(model=self.forward)
        self.calls = 0

    def forward(self, inputs_embeds, use_cache, return_dict):
        self.calls += 1
        keys = inputs_embeds.reshape(1,-1,2,3).transpose(1,2)
        return SimpleNamespace(past_key_values=[(keys,None)])

    def vision_grid(self, frames):
        return torch.stack([torch.randn(CELLS,6,generator=torch.Generator().manual_seed(f.getpixel((0,0))[0]))
                            for f in frames])

    def answer(self, q, windows, group):
        assert all(len(set(w.positions[group]))==64 for w in windows)
        return "A" if group.startswith("keydiff") else "B"


class Memory(list):
    def read(self,partial):
        return self+([partial] if partial else [])


def questions(v):
    return [dict(id=f"{v}-{i}",time=t,task="test",text="?",frames="1",options=["a","b"],answer="A")
            for i,t in enumerate([0.,0.,1.5,2.5,3.5])]


def replay(video,ordinal=0):
    reader = Reader()
    samples = ((i/2,SimpleNamespace(to_image=lambda i=i:Image.new("RGB",(28,28),(i,0,0))))
               for i in range(9))
    record,data = evaluate(reader,video,questions(video),samples,Memory(),ordinal,8,lambda:None)
    assert reader.calls==4
    return record,data


class ProtocolTest(unittest.TestCase):
    def test_no_prefix_keys(self):
        reader = Reader()
        x = torch.arange(CELLS*6,dtype=torch.float32).reshape(1,CELLS,6)-50
        expected = keydiff(x.reshape(CELLS,2,3).transpose(0,1)).numpy()
        np.testing.assert_allclose(lm_scores(reader,x),expected)

    def test_preview_and_previous(self):
        raw = torch.zeros((4,CELLS,2))
        raw[:,:,0] = 1.
        _,prev = visual_scores(Reader.model,raw,None)
        raw[0,5,0] = -1
        scores,state = visual_scores(Reader.model,raw[:2],prev)
        self.assertIs(state,prev)
        self.assertEqual(np.flatnonzero(scores).tolist(),[5,CELLS+5])
        self.assertEqual(scores[5],2.)
        np.testing.assert_equal(visual_scores(Reader.model,raw,state)[0][:2*CELLS],scores)

    def test_seeds_match_016(self):
        rng = np.random.default_rng(1)
        ref = PositionHistory("v")
        for n in (1,3,4,2,4):
            scores = rng.integers(0,40,n*CELLS).astype("f4")
            ids,quota = rank(scores)
            start = ref.frame
            other = ref.choose(scores)
            for seed in SEEDS:
                extra = fresh("v",start,ids[:32],quota,seed)
                self.assertEqual(sorted(ids[:32].tolist()+extra.tolist()),other[f"fresh-{seed}"])

    def test_alternating_clock(self):
        r = Reader()
        raw = torch.ones(4,CELLS,6)
        x = raw.reshape(1,-1,6)
        sel = Selector("v",0,sync=lambda:None)
        with patch("selector017.perf_counter",side_effect=[0,5,7,10,11,13]*2):
            sel.choose(r,raw,x)
            sel.choose(r,raw,x)
        data = sel.arrays(range(8),None)
        self.assertEqual(data["first"].tolist(),[0,1])
        self.assertEqual(data["times_s"].tolist(),[[[5,7],[1,3]],[[1,3],[5,7]]])
        self.assertEqual(r.calls,2)

    def test_frame_aware_overlap(self):
        choices = np.tile(np.arange(32,dtype=np.uint16),(3,2,4,1))
        choices[1,1,0] += CELLS
        choices[2,1,0] += 10
        k,cap,_ = overlap(choices)
        self.assertEqual(k.tolist(),[32,0,22])
        self.assertEqual(cap.tolist(),[32,0,32])

    def test_causal_replay_and_validation(self):
        record,data = replay("v")
        self.assertEqual(record["forwards"],5*len(GROUPS))
        self.assertEqual(data["ends"].tolist(),[1,4,6,8])
        self.assertEqual(record["questions"][3]["window_ends"],[4,6])
        self.assertEqual(data["first"].tolist(),[0,1,0,1])
        validate_trace(record,data)
        rows = window_rows(0,data)
        np.testing.assert_array_equal(rows["anchor_deltas"].cumsum(axis=2),
                                      np.sort(data["choices"][:,:,0],axis=2))
        data["choices"][0,0,1,0] = CELLS
        with self.assertRaisesRegex(ValueError,"Future"):
            validate_trace(record,data)

    def test_report(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            run = object.__new__(Run)
            run.out,run.result,run.full,run.identity = path,path/"smoke.json",False,"test"
            run.config = dict(bootstrap_seed=42,bootstrap_replicates=50)
            run.videos = ["v1","v2"]
            run.items = {v:questions(v) for v in run.videos}
            run.lengths = dict.fromkeys(run.videos,8)
            run.examples = dict.fromkeys(run.videos,8)
            run.ref = dict(predictions=[],prediction_columns=["video_index","id","time","task","seen","answer",
                                                              *[f"fresh-{s}" for s in SEEDS]])
            for i,v in enumerate(run.videos):
                record,data = replay(v,i)
                for q in record["questions"]:
                    run.ref["predictions"].append([i,q["id"],q["time"],q["task"],q["seen"],q["answer"],"A","A","A"])
                data["times_s"][:] = [[0.005,0.006],[0.001,0.002]]
                data["times_s"][::2,1,:] = 0.09
                record.update(gpu_index="5",gpu="fake",torch="test",run=run.identity,
                              trace=run.trace_path(v).name,sha256=write_trace(run.trace_path(v),data))
                save(run.path(v),record)
            result = summarize(run)
            self.assertAlmostEqual(result["selection_speedup"],3)
            self.assertEqual(result["delta_ci95_pp"],[-100.,-100.])
            self.assertEqual(result["complete_windows"],4)
            self.assertEqual(sum(result["overlap"]["histogram"]),4)
            self.assertEqual(sum(result["changed_keydiff_answers_vs_016"].values()),0)
            self.assertTrue(all(p.exists() for p in outputs(run)))
            tiles = json.loads(outputs(run)[3].read_text())["frames"]
            self.assertEqual(len(tiles),8)
            self.assertEqual(sum(len(t["shared"])+len(t["keydiff_only"]) for t in tiles),64)
            with self.assertRaises(ValueError):
                register(run,result,False)
            run.trace_path(v).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"checksum"):
                load_trace(run,record)

    def test_reference_protocol(self):
        # Supply synthetic questions with a matching annotation hash, using the real reference schemas.
        items = {f"sample_{n}/video.mp4":questions(n) for n in range(1,501)}
        digest = hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for source,key in ((plan.plan016.REFERENCE,"protocol"),(plan.REFERENCE,"config")):
                obj = json.loads(source.read_text(encoding="utf8"))
                obj[key]["annotation_sha256"] = digest
                obj[key]["exclusions"][0]["question_ids"] = [q["id"] for q in items[previous.EXCLUDED]]
                save(root/source.name,obj)
            np.savez(root/(plan.REFERENCE.stem+"-videos.npz"),videos=obj["config"]["videos"],
                     frames=np.arange(499)+4)
            with patch.object(plan,"REFERENCE",root/plan.REFERENCE.name), \
                 patch.object(plan.plan016,"REFERENCE",root/plan.plan016.REFERENCE.name), \
                 patch.object(previous,"questions",return_value=items):
                full = Run("abcdef")
                self.assertEqual(len(full.examples),8)
                self.assertEqual(len(full.videos),499)
                self.assertEqual(Run("abcdef",1).videos,full.videos[:1])
                self.assertNotEqual(full.identity,Run("abcdee").identity)


if __name__=="__main__":
    unittest.main()
