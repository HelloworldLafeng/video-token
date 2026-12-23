"""Offline synthetic checks. No model, video, CUDA or remote access."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plan024 as p
import memory024 as mem
import report024 as report
from stream import replay
import timing_run


class Array(np.ndarray):
    def numpy(self):
        return np.asarray(self)

    def cpu(self):
        return self

    def to(self, device):
        return self

    def clone(self):
        return self.copy()

    def flatten(self, start, end):
        return self.reshape((-1,self.shape[-1]))


def cat(items, dim=0):
    return np.concatenate(items,axis=dim).view(Array)


def fake_torch():
    return patch.dict(sys.modules, {"torch":SimpleNamespace(cat=cat,tensor=lambda x,device:x)})


def visual(pack):
    # A preview is distinguishable from the true pair at the same time.
    ids = np.arange(len(pack)//2*196).reshape(-1,196,1)%196
    pair = np.asarray(pack).reshape(-1,2)
    stamp = (10000*pair[:,0]+pair[:,1])[:,None,None]
    features = (stamp+ids).view(Array)
    raw = np.concatenate([np.sin(features),np.cos(features)],axis=-1).view(Array)
    return features,raw


def feed(memory, start, end, orphan):
    pack,orphan = mem.pair_batch(orphan,range(start,end))
    x,u = visual(pack)
    memory.append(x,u,orphan is not None)
    return orphan


def sample_question(method, n=7):
    q = dict(id="synthetic",task="OCR",options=["left","right"],answer="A",time=16.)
    total = p.grids(n)*196
    a = dict(id=q["id"],task="OCR",answer="A",time=16.,last_pts=12.,prefix="trace",
             frames=n,grids=p.grids(n),odd_preview=bool(n%2),grids_encoded=p.grids(n),
             forward=1,logits=[2.,-1.],prediction="A",text_tokens=10,flush_s=0.2,response_s=0.3)
    if method=="vaster":
        a.update(dense_tokens=392,base_tokens=128,overlap=64,layout_sha256="0"*64,recent_samples=3)
        total = 456
    elif method=="fluxmem":
        a.update(memory_read_s=0.03,layout_sha256="0"*64)
    else:
        a.update(kv_min=total,kv_max=total)
    a.update(visual_tokens=total,input_tokens=10+total)
    return q,a


class Test024(unittest.TestCase):
    def test_pair_timeline(self):
        orphan = None
        complete = []
        count = 0
        prefixes = []
        for n in range(1,39):
            pack,orphan = mem.pair_batch(orphan,[n])
            self.assertEqual(pack,[n,n] if n%2 else [n-1,n])
            if not n%2:
                complete.extend(pack)
            self.assertEqual(complete,list(range(1,n//2*2+1)))
            count += len(pack)//2
            prefixes.extend([{"frames":n}]*2)
            self.assertEqual(count,p.encoded_grids(prefixes))
            self.assertEqual(n-2*p.tail_start(n),min(n,3 if n%2 else 4))

    def test_replay_repeated_time_does_not_rewrite(self):
        class Frame:
            def to_image(self):return self
            def convert(self, mode):return self
        class Fake:
            kv_s = compression_s = 0
            def reset(self, video):self.n=0
            def write(self, frames):self.n+=len(frames)
            def answer(self,q):
                self.prompt = sorted(q)
                return "A"
            def read_stats(self):return {"seen":self.n}
        data = [dict(id=str(i),time=t,answer="A",text="q",options=["x","y"],task="OCR")
                for i,t in enumerate([0,0,3.99,4,30,32])]
        b = Fake()
        row = replay(b,((2*i,Frame()) for i in range(17)),data,lambda:0.,"vid")
        self.assertEqual([a["seen"] for a in row["questions"]],[1,1,2,3,16,17])
        self.assertEqual(b.prompt,["id","options","text"])
        self.assertEqual(p.encoded_grids(row["questions"]),11)

    def test_mrope_coordinates(self):
        coords = mem.visual_positions(np.array([0,13,14,195,196,391,392]),7)
        self.assertEqual(coords[0].tolist(),[7,7,7,7,15,15,23])
        self.assertEqual(coords[1].tolist(),[7,7,8,20,7,20,7])
        self.assertEqual(coords[2].tolist(),[7,20,7,20,7,20,7])
        self.assertEqual(mem.suffix_start(4,7),21)
        self.assertEqual(mem.suffix_start(5,7),24)

    def test_causal_vaster_boundaries(self):
        with fake_torch():
            step,whole = mem.Vaster("clip"),mem.Vaster("clip")
            orphan = None
            for n in range(1,322):
                orphan=feed(step,n-1,n,orphan)
                self.assertEqual(step.start,n//4*2)
                vectors,points,stats = step.read(n,"cpu")
                self.assertEqual(len(vectors),len(points))
                self.assertEqual(stats["base_tokens"],min(64,(n+3)//4)*64)
                self.assertEqual(points[-stats["dense_tokens"]:],list(range(p.tail_start(n)*196,p.grids(n)*196)))
                if n%16==0:
                    feed(whole,n-16,n,None)
                    expected = whole.read(n,"cpu")
                    self.assertEqual(points,expected[1])
                    np.testing.assert_array_equal(vectors,expected[0])
                    np.testing.assert_array_equal(whole.last,step.last)
                if n%2:
                    self.assertEqual(vectors[-1,0],(n-1)*10001+195)

    def test_fluxmem_replaces_preview(self):
        state=mem.Flux(None)
        orphan=None
        for i in range(12):
            pack,orphan=mem.pair_batch(orphan,[i])
            state.append(visual(pack)[0],orphan is not None)
            seq=cat(state.prefix())
            expected=list(range(i+1))+([i] if i%2==0 else [])
            np.testing.assert_array_equal(seq,visual(expected)[0].flatten(0,1))

    def test_validate_all_and_reject_mismatch(self):
        for method in p.METHODS:
            q,a = sample_question(method)
            p.validate_answer(method,a,q)
            for change in [dict(grids=3),dict(logits=[float("nan"),1.]),dict(prediction="B"),
                           dict(odd_preview=False),dict(input_tokens=1)]:
                with self.assertRaises(ValueError):
                    p.validate_answer(method,dict(a,**change),q)
        for change in (dict(base_tokens=64),dict(overlap=0),dict(recent_samples=4)):
            with self.assertRaises(ValueError):
                p.validate_answer("vaster",dict(a,**change),q)

    def test_fixed_reference_and_separate_pilot(self):
        path = next((p.HERE.parent/"014-auto8/results").glob("*.json"))
        ref=json.loads(path.read_bytes())
        self.assertEqual(p.fingerprint(ref),p.REF14)
        cfg=ref["config"]
        items={v:[dict(id=str(i),time=1.,task="OCR")] for i,v in enumerate(cfg["videos"])}
        with patch.object(p.ovo,"roster",return_value=items),patch.object(timing_run,"panel",return_value=cfg["panel_indices"]):
            run=p.Study("a"*40)
            small=p.Study("a"*40,True)
        self.assertNotEqual(run.identity,small.identity)
        self.assertNotEqual(run.path("fluxmem",0),small.path("fluxmem",0))
        self.assertEqual(len(run.indices),512)
        self.assertEqual(sum(run.expected[i] for i in small.indices),1570)
        self.assertEqual(len(run.panel),128)
        self.assertEqual(sum(n%2 for n in run.expected),256)
        self.assertEqual(sum(map(p.grids,run.expected)),35972)
        self.assertEqual(set(run.config["methods"]),{"vaster","fluxmem","hermes"})

    def test_three_way_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows={}
            for method in p.METHODS:
                q,a=sample_question(method)
                rows[method]=[dict(video="x",input_digest="h",questions=[a],gpu_index="0",gpu_class="idle",
                                   gpu="fake",frames=7,peak_bytes=100,peak_reserved_bytes=200,min_free_mib=10,
                                   max_outside_mib=1,decode_s=0.1,kv_s=0.05,compression_s=0.03,write_s=0.25,wall_s=0.46)]
                rows[method]=[dict(rows[method][0], video=str(i),
                                   questions=[dict(a,id=str(i),task=list(p.ovo.EXPECTED)[i%9])])
                              for i in range(128)]
            run=SimpleNamespace(indices=range(128),panel=set(range(128)),config={},verification={},pilot=False,
                                read=lambda m,i:rows[m][i],target=Path(tmp)/"report.json")
            with patch.multiple(report,NVIDEOS=128,NFRAMES=896,NQUESTIONS=128), \
                 contextlib.redirect_stdout(io.StringIO()):
                out=report.summarize(run)
            self.assertEqual(len(out["table"]),3)
            self.assertEqual(out["table"]["fluxmem"]["timing"]["projected_tokens"],784*128)
            self.assertEqual(out["table"]["vaster"]["scores"]["RT_BT"],100)
            self.assertAlmostEqual(out["table"]["fluxmem"]["timing"]["mean_memory_in_read_ms"],30.)
            self.assertEqual(len(run.target.with_suffix(".csv").read_text().splitlines()),4)
            rows["hermes"][0]["questions"][0]["prefix"]="wrong"
            with self.assertRaises(ValueError):
                report.check_pairing(rows)


if __name__=="__main__":
    unittest.main()
