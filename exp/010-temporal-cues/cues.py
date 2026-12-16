"""Independent frame boundaries, presentation-time labels and a stable Oldest tie break."""
import sys

import numpy as np
from PIL import Image

from design import HERE, ovo, require

sys.path.insert(0, str(HERE.parent / "006-budget-allocation"))
try:
    from policies import (ANCHORS, BUDGET, CELLS, WINDOW, global_quota, oldest,
                          permutation, select_anchors, temporal_scores)
finally:
    sys.path.pop(0)


def gradients(frames):
    """Mean absolute horizontal + vertical differences, directly from RGB frames."""
    gray = np.stack([np.asarray(im.convert("L").resize((224, 224), Image.Resampling.BILINEAR),
                                dtype=np.int16) for im in frames])
    energy = np.zeros_like(gray)
    energy[:, :, :-1] = np.abs(np.diff(gray, axis=2))
    energy[:, :-1, :] += np.abs(np.diff(gray, axis=1))
    # All cells have area 16x16. Use integer sums for exact ties.
    return energy.reshape(len(frames), 14, 16, 14, 16).sum(axis=(2, 4)).reshape(len(frames), CELLS)


class GradientHistory:
    """Drop-in selector for G's separate 007 VisualMemory. No question enters this class."""
    def __init__(self, video):
        self.video = video
        self.frame = 0
        self.previous = None
        self.last = np.full(CELLS, -1, dtype=np.int64)
        self.groups = ["G"]
        self.pending = np.empty((0, CELLS), dtype=np.int64)

    def push(self, energy):
        self.pending = np.concatenate((self.pending, energy))

    def choose(self, n, key_factory, vision_factory):
        require(1 <= n <= WINDOW and n <= len(self.pending), "Pixel history misaligned")
        unit = vision_factory()
        scores = temporal_scores(unit, self.previous)
        scores = scores if isinstance(scores, np.ndarray) else scores.cpu().numpy()
        require(scores.shape == (n, CELLS) and np.isfinite(scores).all(), "Invalid score grid")
        aq, eq = global_quota(scores)
        anchors = select_anchors(scores, aq)
        last = self.last if n == WINDOW else self.last.copy()
        keep = []
        for f, cells in enumerate(anchors):
            stamp = self.frame + f
            order = permutation(self.video, ovo.SEED, stamp)
            # The original oldest() then stably sorts by last-selected time.
            # Priority is (oldest timestamp, highest gradient, original permutation).
            order = order[np.argsort(-self.pending[f, order], kind="stable")]
            extras = oldest(last, cells, eq[f], order, stamp)
            keep.extend((f*CELLS + cells).tolist())
            keep.extend((f*CELLS + extras).tolist())
        if n == WINDOW:
            self.frame += n
            self.previous = unit[-1].copy() if isinstance(unit, np.ndarray) else unit[-1].clone()
            self.pending = self.pending[n:]
        require(len(set(keep)) == BUDGET, "Expected 64 distinct positions")
        return {"G": sorted(keep)}


def frame_ids(state):
    """Reconstruct the row-to-frame map for 007's sparse/dense union."""
    cutoff = max(0, state.seen - state.keep)
    ids = [p // CELLS for w in state.memory.read(state.partial)
           for p in w.positions if p // CELLS < cutoff]
    ids.extend(f for f in range(cutoff, state.seen) for _ in range(CELLS))
    return np.asarray(ids, dtype=np.int64)


def boundaries(ids, seen, times):
    """Return insert-before row offsets. Sparse tags use true window-start PTS."""
    require(len(ids) > 0 and np.all(ids[1:] >= ids[:-1]) and ids[-1] == seen - 1, "Bad frame order")
    starts = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    tags = []
    previous = None
    for row in [0, *starts.tolist()]:
        f = int(ids[row])
        # A dense frame may share the same window as earlier sparse rows.
        dense = f >= seen - 3
        key = (dense, f if dense else f // WINDOW * WINDOW)
        if key != previous:
            tags.append((row, int(times[key[1]])))
            previous = key
    return starts.tolist(), tags


def prune_times(state, times):
    # The first PTS must survive even if the first frame received zero positions.
    windows = state.memory.older + [state.memory.last, state.partial]
    keep = {w.index*WINDOW for w in windows if w is not None}
    keep.update(range(max(0, state.seen - 3), state.seen))
    return {i: times[i] for i in keep}


def insertion_order(length, insertions):
    """One gather instead of many small GPU operations; IDs use the text vocabulary."""
    tokens, order = [], []
    previous = 0
    for offset, ids in insertions:
        require(previous <= offset < length and ids, "Bad insertion")
        order.extend(range(previous, offset))
        pos = length + len(tokens)
        order.extend(range(pos, pos+len(ids)))
        tokens.extend(ids)
        previous = offset
    order.extend(range(previous, length))
    return tokens, order


def changes(base_positions, gradient_positions):
    """Compare frame counts and return the number of different time/position pairs."""
    a = np.asarray(base_positions, dtype=np.int64)
    b = np.asarray(gradient_positions, dtype=np.int64)
    require(np.array_equal(a // CELLS, b // CELLS), "G changed frame quotas")
    return len(set(base_positions).difference(gradient_positions))
