"""Independent, from-prefix reconstruction. No history shared with the online selector."""
import hashlib

import numpy as np

from plan025 import require


def window_permutation(length):
    """At 392 pixels: 14x14 output cells, visited in clipped 4x4 ViT windows."""
    return [t*196 + y*14 + x for t in range(length)
            for row in range(0,14,4) for col in range(0,14,4)
            for y in range(row,min(row+4,14)) for x in range(col,min(col+4,14))]


def select(video,scores,n,width):
    """Select global ranks, resolve age ties, sample windows, union the tail."""
    require(width in (1,2) and scores.shape==((n+width-1)//width,196)
            and np.isfinite(scores).all(), "Invalid score grid")
    window = 4//width
    windows = []
    age = np.full(196,-1,np.int64)
    for start in range(0,len(scores),window):
        block = scores[start:start+window]
        ranked = np.argsort(-block.flatten(),kind="stable")
        anchors = ranked[:32]
        quota = np.bincount(ranked[32:64]//196,minlength=len(block))
        selected = []
        for j,count in enumerate(quota):
            t = start+j
            chosen = anchors[anchors//196==j]%196
            seed = hashlib.sha256(f"002:{video}:42:{t}".encode()).digest()[:8]
            order = np.random.default_rng(int.from_bytes(seed,"big")).permutation(196)
            order = order[~np.isin(order,chosen)]
            fill = order[np.argsort(age[order],kind="stable")[:count]]
            cells = np.concatenate((chosen,fill))
            age[cells] = t
            selected.extend((t*196+cells).tolist())
        require(len(set(selected))==64,"Window did not retain 64 positions")
        windows.append(selected)
    last = len(windows)-1
    earlier = sorted(range(last),key=lambda k:hashlib.sha256(
        f"001:42:{video}:{k}".encode()).digest()[:8])[:63]
    keep = set(range(max(n-3,0)//width*196,len(scores)*196))
    for w in earlier+[last]:
        keep.update(windows[w])
    return sorted(keep)


def from_features(video,features,n,width):
    """Recompute all changes without incremental state or partial-window logic."""
    import torch
    center = features[0].mean(0)
    center = center / ((center*center).sum()**0.5 + 1e-12)
    first = (features[0]*center).sum(-1)[None]
    following = (features[1:]*features[:-1]).sum(-1)
    scores = 1 - torch.cat((first,following)).clip(-1,1)
    return select(video,scores.cpu().numpy(),n,width)
