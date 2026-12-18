"""Identical fresh selection, but two independent, question-free importance maps."""
import importlib.util
from time import perf_counter

import numpy as np

from plan017 import (ANCHORS, BUDGET, CELLS, HERE, METHODS, SEEDS, WINDOW, permutation, require)
from selection016 import keydiff

# 002 and 006 both have policies.py. Never replace the already loaded 002 module.
spec = importlib.util.spec_from_file_location("temporal_policy_006",
                                              HERE.parent/"006-budget-allocation/policies.py")
temporal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(temporal)


def lm_scores(reader, tokens):
    import torch
    inputs = torch.cat((reader.prefix_embed,tokens),dim=1)
    output = reader.lm.model(inputs_embeds=inputs,use_cache=True,return_dict=True)
    keys = output.past_key_values[-1][0]
    require(keys.ndim==4 and keys.shape[0]==1 and keys.size(2)==inputs.size(1), "Bad Key layout")
    return keydiff(keys[0,:,-tokens.size(1):,:]).cpu().numpy()


def visual_scores(model, raw, previous):
    from torch.nn.functional import normalize
    unit = normalize(model.apply_pooling(raw).float(),dim=-1)
    scores = temporal.temporal_scores(unit,previous)
    # A partial window can be revisited. Do not condition its future on question times.
    next_previous = unit[-1].clone() if len(unit)==WINDOW else previous
    return scores.flatten().cpu().numpy(), next_previous


def rank(scores):
    require(scores.ndim==1 and np.isfinite(scores).all() and len(scores)%CELLS==0
            and 0<len(scores)<=CELLS*WINDOW, "Invalid score grid")
    ids = np.argsort(-scores,kind="stable")[:BUDGET]
    return ids, np.bincount(ids[ANCHORS:]//CELLS,minlength=len(scores)//CELLS)


def fresh(video, start, anchors, quota, seed):
    out = []
    for f,n in enumerate(quota):
        order = permutation(video,seed,start+f)
        valid = np.ones(CELLS,dtype=bool)
        valid[anchors[anchors//CELLS==f]%CELLS] = False
        out.extend((f*CELLS+order[valid[order]][:n]).tolist())
    return np.array(out,dtype=np.int64)


def synchronize():
    import torch
    torch.cuda.synchronize()


class Selector:
    def __init__(self, video, ordinal, sync=synchronize):
        self.video, self.ordinal, self.sync = video,ordinal,sync
        self.frame, self.previous = 0,None
        self.calls = []

    def choose(self, reader, raw, tokens):
        n = len(raw)
        require(0<n<=WINDOW and tokens.shape[:2]==(1,n*CELLS), "Wrong visual prefix")
        end = self.frame+n
        require(not self.calls or self.calls[-1][0]<end, "Repeated or out-of-order window")
        first = (self.ordinal+len(self.calls))%2
        measured = {}
        for j in (first,1-first):
            self.sync()
            begin = perf_counter()
            if j==0:
                scores = lm_scores(reader,tokens)
            else:
                scores,self.previous = visual_scores(reader.model,raw,self.previous)
            self.sync()
            scored = perf_counter()
            ranked,quota = rank(scores)
            anchors = ranked[:ANCHORS]
            extra = fresh(self.video,self.frame,anchors,quota,SEEDS[0])
            selected42 = sorted(anchors.tolist()+extra.tolist())
            stop = perf_counter()  # no device work after the score has been copied to the host
            measured[j] = (scores,ranked,quota,extra,selected42,scored-begin,stop-begin)

        # Never time three seeds as though all three were needed in deployment.
        choices = np.empty((2,1+len(SEEDS),ANCHORS),dtype=np.uint16)
        times = np.empty((2,2),dtype=np.float64)
        maps = np.zeros((2,WINDOW*CELLS),dtype=np.float32)
        selected = {}
        for j,method in enumerate(METHODS):
            scores,ranked,quota,extra,selected42,score_s,select_s = measured[j]
            maps[j,:len(scores)] = scores
            times[j] = score_s,select_s
            anchors = ranked[:ANCHORS]
            choices[j,0] = anchors
            choices[j,1] = extra
            selected[f"{method}-{SEEDS[0]}"] = selected42
            for i,seed in enumerate(SEEDS[1:],2):
                extra = fresh(self.video,self.frame,anchors,quota,seed)
                choices[j,i] = extra
                selected[f"{method}-{seed}"] = sorted(anchors.tolist()+extra.tolist())
        self.calls.append((end,first,choices,times,maps))
        if n==WINDOW:
            self.frame=end
        return selected

    def arrays(self, pts, example):
        ends,first,choices,times,maps=zip(*self.calls)
        return dict(pts=np.asarray(pts,dtype=np.float64), ends=np.asarray(ends,dtype=np.int32),
                    first=np.asarray(first,dtype=np.uint8), choices=np.stack(choices),
                    times_s=np.stack(times), scores=np.stack(maps), example_rgb=example)
