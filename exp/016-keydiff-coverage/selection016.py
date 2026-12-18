"""KeyDiff visual scoring, matched quotas and compact grid traces, without question access."""
import hashlib
import os

import numpy as np

from plan016 import (ANCHORS, BLOCK, BUDGET, CELLS, GROUPS, SIDE, TRACE_ROWS, WINDOW,
                     PositionHistory, require)


def keydiff(keys):
    """[KV heads, visual tokens, head dim] -> one score per token, higher is kept."""
    import torch.nn.functional as F
    if keys.ndim != 3 or not 0 < keys.size(1) <= WINDOW*CELLS or keys.size(1) % CELLS:
        raise ValueError("Expected only the current window's visual keys")
    k = keys.float()
    # Sec. 3.2, efficient variant used in experiments: raw key mean, NOT mean direction
    # of unit-normalized keys. Do not average K across heads before computing cosine.
    center = k.mean(dim=1, keepdim=True)
    return -F.cosine_similarity(k, center, dim=-1, eps=1e-8).mean(dim=0)


def block_counts(choices):
    """[full windows, anchor + 10 policies, 32] -> [blocks, 11, 14, 14] uint8."""
    windows = BLOCK // WINDOW
    n = len(choices) // windows
    shape = (n, len(TRACE_ROWS), SIDE, SIDE)
    if not n:
        return np.zeros(shape, dtype=np.uint8)
    cells = choices[:n*windows].reshape(n, windows, len(TRACE_ROWS), ANCHORS) % CELLS
    base = np.arange(n*len(TRACE_ROWS)).reshape(n, 1, len(TRACE_ROWS), 1)*CELLS
    counts = np.bincount((cells+base).ravel(), minlength=n*len(TRACE_ROWS)*CELLS)
    return counts.reshape(shape).astype(np.uint8)


class Trace:
    def __init__(self, video):
        self.history = PositionHistory(video)
        self.ends, self.choices, self.top_scores = [], [], []

    def select(self, scores):
        scores = np.asarray(scores, dtype=np.float32)
        require(scores.ndim == 1 and np.isfinite(scores).all() and 0 < len(scores) <= WINDOW*CELLS
                and len(scores)%CELLS == 0, "Invalid KeyDiff scores")
        end = self.history.frame + len(scores)//CELLS
        require(not self.ends or self.ends[-1] < end, "Repeated or out-of-order window")
        ranks = np.argsort(-scores, kind="stable")[:BUDGET]
        anchors = ranks[:ANCHORS]
        chosen = self.history.choose(scores)
        # 002 returns positions in time/raster order. Recover the actual supplement
        # by set membership, never by taking the last 32 elements of a sorted mask.
        is_anchor = np.zeros(len(scores), dtype=bool)
        is_anchor[anchors] = True
        selected = np.asarray([chosen[g] for g in GROUPS[1:]], dtype=np.int64)
        main = is_anchor[selected]
        require(np.all(main.sum(axis=1) == ANCHORS), "Missing shared anchor")
        extra = selected[~main].reshape(len(selected), ANCHORS)
        self.ends.append(end)
        self.choices.append(np.vstack((anchors, ranks[ANCHORS:], extra)).astype(np.uint16))
        self.top_scores.append(scores[ranks])
        return {"top64": sorted(ranks.tolist()), **chosen}

    def arrays(self, pts):
        ends = np.asarray(self.ends, dtype=np.int32)
        choices = np.asarray(self.choices, dtype=np.uint16)
        counts = block_counts(choices[ends%WINDOW == 0])
        # Independent cross-check with the original 002 coverage accumulator.
        original = self.history.coverage()
        require(len(counts) == original["blocks"], "Block count mismatch")
        for j, group in enumerate(TRACE_ROWS[2:], 2):
            require(np.count_nonzero(counts[:,j]) == original["sum_unique_extra_cells"][group],
                    f"002 coverage mismatch: {group}")
        return dict(pts=np.asarray(pts,dtype=np.float64), ends=ends, choices=choices,
                    top_scores=np.asarray(self.top_scores,dtype=np.float32), block_counts=counts)


def validate_trace(record, arrays):
    n = record["frames"]
    pts, ends, choices, scores, counts = (arrays[k] for k in
                                        ("pts","ends","choices","top_scores","block_counts"))
    require(pts.shape == (n,) and np.isfinite(pts).all() and pts[0] >= 0
            and np.all(np.diff(pts) >= 0), "Bad frame PTS")
    expected = set(range(WINDOW, n+1, WINDOW))
    for q in record["questions"]:
        seen = int(np.searchsorted(pts, q["time"], side="right"))
        require(seen == q["seen"] and seen and pts[seen-1] == q["last_pts"], "Question sees wrong prefix")
        expected.add(seen)
        require(all(x > 0 and x % WINDOW == 0 for x in q["window_ends"][:-1]), "Invalid past windows")
    require(ends.tolist() == sorted(expected) and choices.shape == (len(ends),len(TRACE_ROWS),ANCHORS)
            and scores.shape == (len(ends),BUDGET) and np.isfinite(scores).all()
            and np.all(np.diff(scores,axis=1) <= 0), "Invalid window trace")
    require(choices.dtype == np.uint16 and np.all(choices < (((ends-1)%WINDOW+1)*CELLS)[:,None,None]),
            "Position outside visible window")
    anchors = np.broadcast_to(choices[:, :1], choices[:, 1:].shape)
    combined = np.concatenate((anchors,choices[:,1:]),axis=2)
    ordered = np.sort(combined,axis=2)
    require(np.all(ordered[:,:,1:] != ordered[:,:,:-1]), "Duplicate position or anchor overlap")
    require(np.all(ordered//CELLS == ordered[:,:1]//CELLS), "Mismatched per-frame budget")
    require(np.array_equal(counts,block_counts(choices[ends%WINDOW == 0]))
            and len(counts) == record["blocks"] and np.all(counts.sum(axis=(2,3)) == 128),
            "Corrupt or incomplete coverage blocks")
    return counts


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_trace(path, arrays):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)
    return checksum(path)


def load_counts(path, record):
    require(checksum(path) == record["sha256"], f"Trace checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as arrays:
        return validate_trace(record, arrays)
