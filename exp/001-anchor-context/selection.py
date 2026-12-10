"""All selectors operate on a single available window, without text or labels."""
from collections import Counter
from time import perf_counter

import numpy as np
import torch.nn.functional as F

GROUPS = ("A", "S", "T0", "Tm", "S-shuffle", "T0-shuffle", "Tm-shuffle")
ANCHORS, BUDGET, SIDE, MATCH_RADIUS = 32, 64, 14, 2
CELLS = SIDE * SIDE


def descriptors(vision):
    # Normalize the 3x3 patch-average on the original frame grid, clipping at edges.
    grid = vision.float().reshape(-1, SIDE, SIDE, vision.shape[-1]).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(grid, 3, stride=1, padding=1, count_include_pad=False)
    return F.normalize(pooled, dim=1).permute(0, 2, 3, 1).contiguous().cpu().numpy()


def neighbors(anchor, method, desc):
    frame, cell = divmod(anchor, CELLS)
    y, x = divmod(cell, SIDE)
    if method == "S":
        # Fixed direction order, interleaved across anchors below.
        return [frame * CELLS + r * SIDE + c for r, c in
                [(y-1, x), (y, x+1), (y+1, x), (y, x-1)]
                if 0 <= r < SIDE and 0 <= c < SIDE]
    if not frame:
        return []
    if method == "T0":
        return [anchor - CELLS]
    lo_y, lo_x = max(0, y-MATCH_RADIUS), max(0, x-MATCH_RADIUS)
    area = desc[frame-1, lo_y:y+MATCH_RADIUS+1, lo_x:x+MATCH_RADIUS+1]
    sim = np.einsum("ijk,k->ij", area, desc[frame, y, x])
    # Prefer the nearest coordinate on an exact tie.
    ys, xs = np.where(sim == sim.max())
    i = np.argmin((ys + lo_y - y)**2 + (xs + lo_x - x)**2)
    return [(frame-1)*CELLS + (int(ys[i])+lo_y)*SIDE + int(xs[i])+lo_x]


def select(scores, vision, seed):
    ranking = np.argsort(-scores, kind="stable").tolist()
    anchors = ranking[:ANCHORS]
    selected = {"A": sorted(ranking[:BUDGET])}
    counts, costs = {"A": 0}, {"A": 0.0}
    for group in ("S", "T0", "Tm"):
        start = perf_counter()
        desc = descriptors(vision) if group == "Tm" else None
        candidates = [neighbors(a, group, desc) for a in anchors]
        if group == "S":
            # Rotate the first direction; 32 available slots otherwise favor "up".
            for rank, row in enumerate(candidates):
                offset = rank % len(row)
                candidates[rank] = row[offset:] + row[:offset]
        keep = dict.fromkeys(anchors)
        for offset in range(max(map(len, candidates), default=0)):
            for row in candidates:
                if offset < len(row) and len(keep) < BUDGET:
                    keep[row[offset]] = None
        counts[group] = len(keep) - len(anchors)
        for token in ranking:
            if len(keep) == BUDGET:
                break
            keep[token] = None
        selected[group] = sorted(keep)
        costs[group] = perf_counter() - start

        # Same anchors, same number of non-anchors per frame including fallback.
        control = group + "-shuffle"
        rng = np.random.default_rng(seed)
        extras = list(keep)[len(anchors):]
        shuffled = anchors.copy()
        for frame, count in sorted(Counter(i // CELLS for i in extras).items()):
            pool = np.setdiff1d(np.arange(frame*CELLS, (frame+1)*CELLS), anchors)
            shuffled.extend(rng.choice(pool, size=count, replace=False).tolist())
        selected[control] = sorted(shuffled)
        counts[control], costs[control] = 0, perf_counter() - start
    return selected, counts, costs
