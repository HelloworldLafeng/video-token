"""Bounded online implementation of 025's single-image layout."""
from bisect import bisect_left

import numpy as np

from plan026 import CELLS, KEEP, SIDE, TIME_STEP, WINDOW, require
from memory024 import History, Window, layout_digest
from cues import global_quota, oldest, permutation, select_anchors, temporal_scores


def spatial_time(index,start):
    frame,cell = index//CELLS,index%CELLS
    return frame*TIME_STEP+start,cell//SIDE+start,cell%SIDE+start


def suffix_start(n,start):
    return start+max((n-1)*TIME_STEP,SIDE-1)+1


class SingleMemory:
    def __init__(self,video):
        self.video = video
        self.history = History(video)
        self.start = self.seen = 0
        self.previous = self.pending = self.preview = self.recent = None
        self.timestamps = np.full(CELLS,-1,dtype=np.int64)

    def _select(self,unit,projected):
        commit = len(unit)==WINDOW
        scores = temporal_scores(unit,self.previous).cpu().numpy()
        require(np.isfinite(scores).all(),"Invalid change score")
        anchors,supplements = global_quota(scores)
        last = self.timestamps if commit else self.timestamps.copy()
        points = []
        for f,cells in enumerate(select_anchors(scores,anchors)):
            t = self.start+f
            extra = oldest(last,cells,supplements[f],permutation(self.video,42,t),t)
            points.extend((f*CELLS+np.concatenate([cells,extra])).tolist())
        points.sort()
        require(len(set(points))==len(points)==64 and sum(anchors)==sum(supplements)==32,"32+32 drift")
        win = Window(self.start//WINDOW,[self.start*CELLS+i for i in points],
                     projected.flatten(0,1)[points].cpu())
        if commit:
            self.history.append(win)
            self.previous = unit[-1].clone()
            self.start += WINDOW
        else:
            self.preview = win

    def append(self,unit,projected,final=True):
        """Commit real four-sample windows. Preview a remainder only at a flush boundary."""
        import torch
        require(len(projected)==len(unit)>0 and unit.shape[1]==projected.shape[1]==CELLS,
                "Expected one spatial grid per frame")
        self.seen += len(projected)
        recent = projected[-KEEP:].cpu()
        if self.recent is not None and len(recent)<KEEP:
            recent = torch.cat([self.recent[-(KEEP-len(recent)):],recent])
        self.recent = recent
        if self.pending is not None:
            u,x = self.pending
            unit,projected = torch.cat([u,unit]),torch.cat([x,projected])
        self.pending = self.preview = None
        end = len(unit)//WINDOW*WINDOW
        for i in range(0,end,WINDOW):
            self._select(unit[i:i+WINDOW],projected[i:i+WINDOW])
        if end<len(unit):
            self.pending = unit[end:].clone(),projected[end:].clone()
            if final:
                self._select(*self.pending)
        require(self.start == self.seen//WINDOW*WINDOW,"Window misalignment")

    def read(self,device):
        import torch
        require(self.seen and (self.pending is None or self.preview is not None),"Incomplete write")
        cutoff = max(0,self.seen-KEEP)*CELLS
        pieces,points = [],[]
        base = 0
        for win in self.history.read(self.preview):
            k = bisect_left(win.positions,cutoff)
            base += len(win.positions)
            points.extend(win.positions[:k])
            pieces.append(win.embeddings[:k])
        overlap = base-len(points)
        points.extend(range(cutoff,self.seen*CELLS))
        pieces.append(self.recent.flatten(0,1))
        hidden = torch.cat(pieces).to(device)
        require(len(hidden)==len(points) and points==sorted(set(points)), "Layout mismatch")
        return hidden,torch.tensor(points,device=device),dict(
            base_tokens=base,overlap=overlap,dense_tokens=len(self.recent)*CELLS,
            recent_samples=len(self.recent),layout_sha256=layout_digest(points))
