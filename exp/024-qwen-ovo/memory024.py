"""Four real samples per sparse window, two per native Qwen grid."""
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
import hashlib
import numpy as np

from plan024 import CELLS, SIDE, TIME_STEP, grids, require, tail_start
from cues import global_quota, oldest, permutation, select_anchors, temporal_scores


def pair_batch(orphan, frames):
    """Pad the query view only. Keep the original last sample for the next write."""
    pack = ([] if orphan is None else [orphan]) + list(frames)
    require(pack and len(pack) <= 16, "Unexpected OVO write boundary")
    pending = pack[-1] if len(pack)%2 else None
    if pending is not None:
        pack.append(pending)
    return pack, pending


def visual_positions(indices, start):
    # Absolute raster index over all grids, including those no longer resident.
    grid, cell = indices // CELLS, indices % CELLS
    return (grid*TIME_STEP+start, cell//SIDE+start, cell%SIDE+start)


def suffix_start(n, start):
    return start + max((grids(n)-1)*TIME_STEP, SIDE-1) + 1


def layout_digest(ids):
    return hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()


@dataclass
class Window:
    index: int
    positions: list
    embeddings: object


class History:
    """001's fixed priority sample without importing the OneVision loader."""
    def __init__(self, video):
        self.video = video
        self.older, self.latest = [], None

    def priority(self, w):
        return hashlib.sha256(f"001:42:{self.video}:{w.index}".encode()).digest()[:8]

    def append(self, w):
        if self.latest is not None:
            self.older = sorted(self.older+[self.latest],key=self.priority)[:63]
        self.latest = w

    def read(self, preview):
        past = self.older
        if preview is not None and self.latest is not None:
            past = sorted(past+[self.latest],key=self.priority)[:63]
        return sorted(past+[preview or self.latest],key=lambda w:w.index)


class Vaster:
    """Advance selection history only on a true pair of complete grids."""
    def __init__(self, video):
        self.video = video
        self.memory = History(video)
        self.previous = self.pending = self.partial = self.preview = None
        self.last = np.full(CELLS,-1,dtype=np.int64)
        self.tail = deque(maxlen=2)
        self.start = 0

    def choose(self, unit, projected, commit):
        scores = temporal_scores(unit,self.previous).cpu().numpy()
        require(np.isfinite(scores).all(), "Invalid anchor score")
        aq, sq = global_quota(scores)
        last = self.last if commit else self.last.copy()
        points = []
        for j, anchor in enumerate(select_anchors(scores,aq)):
            t = self.start+j
            extra = oldest(last,anchor,sq[j],permutation(self.video,42,t),t)
            points.extend((j*CELLS+np.concatenate([anchor,extra])).tolist())
        points.sort()
        require(len(set(points)) == len(points) == 64 and sum(aq)==sum(sq)==32, "32+32 drift")
        win = Window(self.start//2,[self.start*CELLS+i for i in points],
                     projected.flatten(0,1)[points].cpu())
        if commit:
            self.previous = unit[-1].clone()
            self.memory.append(win)
            self.start += 2
        else:
            self.partial = win

    def append(self, features, unit, odd):
        import torch
        self.preview = features[-1].cpu() if odd else None
        real = len(features)-int(odd)
        self.tail.extend(f.cpu() for f in features[max(0,real-2):real])
        if self.pending is not None:
            u, x = self.pending
            unit = torch.cat([u,unit])
            features = torch.cat([x,features])
        self.pending = self.partial = None
        real = len(features)-int(odd)
        for i in range(0,len(features),2):
            self.choose(unit[i:i+2],features[i:i+2],i+2<=real)
        if real%2:
            self.pending = unit[real-1:real].clone(), features[real-1:real].clone()

    def read(self, n, device):
        import torch
        windows = self.memory.read(self.partial)
        cutoff = tail_start(n)*CELLS
        end = grids(n)*CELLS
        pieces, points = [], []
        base = 0
        for w in windows:
            k = bisect_left(w.positions,cutoff)
            points.extend(w.positions[:k])
            pieces.append(w.embeddings[:k])
            base += len(w.positions)
        earlier = len(points)
        dense = list(self.tail)+([] if self.preview is None else [self.preview])
        pieces.extend(dense[-2:])
        points.extend(range(cutoff,end))
        hidden = torch.cat(pieces).to(device)
        require(len(hidden)==len(points) and points==sorted(set(points)), "Sparse/dense overlap")
        return hidden, torch.tensor(points,device=device), dict(
            recent_samples=n-2*tail_start(n), base_tokens=base, dense_tokens=end-cutoff,
            overlap=base-earlier, layout_sha256=layout_digest(points))


class Flux:
    """Run the author's unmodified Qwen prefill kernel, with a private concatenated input."""
    def __init__(self, algo):
        self.algo = algo
        self.chunks = []
        self.preview = None

    def append(self, x, odd):
        real = len(x)-int(odd)
        if real:
            self.chunks.append(x[:real].flatten(0,1))
        self.preview = x[-1] if odd else None

    def read(self, model, ids, hidden, pos, grid):
        # process_memory_streaming mutates hidden during long-term merging.
        # hidden is a fresh cat at each question; never expose the stored features to mutation.
        rope = model.model.language_model.rotary_emb(hidden,pos)
        out, _, p, mask, keep = self.algo.process_memory_streaming(
            hidden_states=hidden, position_ids=pos, position_embeddings=rope,
            input_ids=ids, video_grid_thw=grid, pair_distance_threshold=None)
        require(out.shape[1]==len(keep[0]) and mask.all().item(), "Invalid FluxMem prefill")
        return out,p,keep[0]

    def prefix(self):
        return self.chunks + ([] if self.preview is None else [self.preview])
