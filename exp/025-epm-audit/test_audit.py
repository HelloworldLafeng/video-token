"""Offline tests on synthetic signals and the archived 024 arrival boundaries."""
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

from plan025 import ARMS, Audit, REFERENCE, REPORT_HASH, fingerprint, ovo
from oracle025 import select, window_permutation
from report025 import group_stats
import memory024
import timing_run

# Import the previous synthetic tensor stand-ins without importing its test cases.
import test_qwen as fake


def rebuild(video,n):
    frames = list(range(n))+([n-1] if n%2 else [])
    x, u = fake.visual(frames)
    u = np.asarray(u)
    center = u[0].mean(0)
    center /= np.linalg.norm(center)+1e-12
    first = (u[0]*center).sum(-1)[None]
    following = (u[1:]*u[:-1]).sum(-1)
    scores = 1-np.concatenate([first,following]).clip(-1,1)
    return x.flatten(0,1),select(video,scores,n,2)


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads(REFERENCE.read_bytes())
        table = cls.ref["table"]["vaster"]
        cls.videos = cls.ref["config"]["videos"]
        cls.stats = table["question_stats"]
        ordered = iter(cls.stats)
        col = table["video_columns"].index("questions")
        cls.items = {v:[dict(id=k,task=cls.stats[k]["task"],time=1.) for k in
                        [next(ordered) for _ in range(r[col])]]
                     for v,r in zip(cls.videos,table["video_rows"],strict=True)}
        cls.names = [name for name in cls.videos if any(q["task"]=="EPM" for q in cls.items[name])]

    def test_pinned_reference(self):
        self.assertEqual(fingerprint(self.ref),REPORT_HASH)
        with patch.object(ovo,"roster",return_value=self.items), \
             patch.object(timing_run,"panel",return_value=self.ref["config"]["panel_indices"]):
            run = Audit("synthetic")
        self.assertEqual([run.videos[i] for i in run.indices],self.names)
        self.assertEqual(len(self.names),70)
        self.assertEqual(sum(run.expected[i] for i in run.indices),10300)

    def test_full_epm_schedule(self):
        tested = positions = epm = repeats = 0
        with fake.fake_torch():
            for name in self.names:
                state = memory024.Vaster(name)
                orphan,seen,encoded = None,0,0
                for q in self.items[name]:
                    rec = self.stats[q["id"]]
                    n = rec["frames"]
                    repeats += int(n==seen)
                    while seen<n:
                        end = min(n,(seen//16+1)*16)
                        pack,orphan = memory024.pair_batch(orphan,range(seen,end))
                        x,unit = fake.visual(pack)
                        encoded += len(x)
                        state.append(x,unit,orphan is not None)
                        seen = end
                    self.assertEqual(encoded,rec["grids_encoded"])
                    expected,keep = rebuild(name,n)
                    actual,points,info = state.read(n,"cpu")
                    self.assertEqual(keep,points)
                    np.testing.assert_array_equal(expected[keep],actual)
                    for k in ("base_tokens","dense_tokens","recent_samples"):
                        self.assertEqual(info[k],rec[k])
                    tested += 1
                    epm += int(q["task"]=="EPM")
                    positions += len(keep)
        self.assertEqual((tested,epm,repeats,positions),(389,297,35,729379))

    def test_spatial_scatter(self):
        for g in range(1,9):
            a = window_permutation(g)
            self.assertEqual(sorted(a),list(range(g*196)))
            self.assertEqual(a[:8],[0,1,2,3,14,15,16,17])
            self.assertEqual(a[-1],g*196-1)

    def test_single_grid_keeps_last_three(self):
        for n in [1,2,3,4,5,16,17,255,256,257,600]:
            scores = np.random.default_rng(n).random((n,196))
            ids = select("clip",scores,n,1)
            cutoff = max(0,n-3)*196
            self.assertEqual([i for i in ids if i>=cutoff],list(range(cutoff,n*196)))
            self.assertEqual(sorted(set(ids)),ids)
            self.assertLessEqual(len(ids),4096+588)

    def test_paired_accounting(self):
        names = ["old024",*ARMS]
        qs = [dict(correct=dict(zip(names,a)),arms={k:dict(visual=196) for k in ARMS})
              for a in ((1,1,1,0,1),(0,0,0,1,1))]
        stats=group_stats(qs)
        self.assertEqual(stats["interaction_pp"],-50)
        self.assertEqual(stats["comparisons"]["single_vaster_minus_pair_vaster"],
                         dict(gains=1,losses=1,delta_pp=0))


if __name__=="__main__":
    unittest.main()
