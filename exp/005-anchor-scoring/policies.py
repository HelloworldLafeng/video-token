"""Five anchor rankings. The same timestamp-only Oldest policy completes each set."""
import hashlib
from time import perf_counter

import numpy as np

SIDE, ANCHORS, BUDGET, WINDOW, BLOCK = 14, 32, 64, 4, 16
CELLS = SIDE * SIDE
SEEDS = (42, 43, 44)
METHODS = ("original", "spatial", "temporal", "joint", "change")
GROUPS = tuple(f"{m}-{s}" for s in SEEDS for m in METHODS)
ALPHA = 0.5
COMPONENTS = {
    "original": (),
    "spatial": ("spatial",),
    "temporal": ("temporal",),
    "joint": ("spatial", "temporal", "fusion"),
    "change": ("change",),
}


def permutation(video, seed, frame):
    key = f"002:{video}:{seed}:{frame}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    return rng.permutation(CELLS)


def percentile_ticks(x):
    """All ranks share the same denominator 2*(CELLS-1), omitted for sorting."""
    ranks = np.empty(x.shape, dtype=np.int32)
    for out, row in zip(ranks, x):
        ordered = np.sort(row)
        out[:] = ordered.searchsorted(row, "left") + ordered.searchsorted(row, "right") - 1
    return ranks


def spatial_scores(keys):
    """Mean L2 over actual four-neighbors. Each edge contributes to both endpoints."""
    grid = keys.reshape(len(keys), SIDE, SIDE, -1)
    horizontal = ((grid[:, :, 1:] - grid[:, :, :-1])**2).sum(-1)**0.5
    vertical = ((grid[:, 1:] - grid[:, :-1])**2).sum(-1)**0.5
    total = grid[..., 0] * 0
    degree = total + 4
    degree[:, 0] -= 1
    degree[:, -1] -= 1
    degree[:, :, 0] -= 1
    degree[:, :, -1] -= 1
    total[:, :, :-1] += horizontal
    total[:, :, 1:] += horizontal
    total[:, :-1] += vertical
    total[:, 1:] += vertical
    return (total / degree).reshape(len(keys), CELLS)


def temporal_scores(unit, previous):
    """Cosine distance to the immediately preceding sampled frame at each cell."""
    out = unit[..., 0] * 0
    if previous is not None:
        out[0] = 1 - (unit[0] * previous).sum(-1).clip(-1, 1)
    if len(unit) > 1:
        out[1:] = 1 - (unit[1:] * unit[:-1]).sum(-1).clip(-1, 1)
    return out


def as_array(x):
    # Only score maps cross from the GPU, never the full descriptor history.
    return x if isinstance(x, np.ndarray) else x.cpu().numpy()


def select_anchors(scores, quota):
    return [np.argsort(-row, kind="stable")[:k] for row, k in zip(scores, quota)]


def oldest(last, anchors, quota, order, stamp):
    """No score or feature enters this step. Identical to 002, including tie order."""
    available = np.ones(CELLS, dtype=bool)
    available[anchors] = False
    pool = order[available[order]]
    extra = pool[np.argsort(last[pool], kind="stable")[:quota]]
    last[anchors] = stamp
    last[extra] = stamp
    return extra


class History:
    def __init__(self, video, methods=METHODS, seeds=SEEDS):
        self.video, self.methods, self.seeds = video, methods, seeds
        self.groups = [f"{m}-{s}" for s in seeds for m in methods]
        self.last = {g: np.full(CELLS, -1, dtype=np.int64) for g in self.groups}
        self.previous_vision = self.previous_rank = None
        self.frame = self.calls = 0
        self.map_seconds = dict.fromkeys(("spatial", "temporal", "fusion", "change"), 0.)
        self.anchor_seconds = dict.fromkeys(methods, 0.)
        self.oldest_seconds = dict.fromkeys(self.groups, 0.)
        self.covered = {g: set() for g in self.groups}
        self.totals = dict.fromkeys(self.groups, 0)
        self.changed = {part: dict.fromkeys(self.groups, 0)
                        for part in ("anchors", "extras", "all")}
        self.state_bytes = {m: self.last[f"{m}-{seeds[0]}"].nbytes for m in methods}

    def maps(self, raw, keys, vision_factory):
        # CPU arrays or torch tensors; GPU reductions finish before timing stops.
        result = {"original": raw}
        commit = len(raw) == WINDOW
        if "spatial" in self.methods or "joint" in self.methods:
            start = perf_counter()
            result["spatial"] = as_array(spatial_scores(keys))
            self.map_seconds["spatial"] += perf_counter() - start
        if "temporal" in self.methods or "joint" in self.methods:
            start = perf_counter()
            unit = vision_factory()
            if unit.shape[:2] != raw.shape:
                raise ValueError("Expected one 14x14 feature grid per frame")
            if commit:
                # Clone only one frame; a slice would retain the whole backing tensor.
                next_vision = unit[-1].copy() if isinstance(unit, np.ndarray) else unit[-1].clone()
            result["temporal"] = as_array(temporal_scores(unit, self.previous_vision))
            if commit:
                self.previous_vision = next_vision
            for m in ("temporal", "joint"):
                if m in self.methods:
                    self.state_bytes[m] = self.last[self.groups[0]].nbytes + CELLS*unit.shape[-1]*4
            self.map_seconds["temporal"] += perf_counter() - start
        if "joint" in self.methods:
            start = perf_counter()
            result["joint"] = (ALPHA*percentile_ticks(result["spatial"]) +
                               (1-ALPHA)*percentile_ticks(result["temporal"]))
            self.map_seconds["fusion"] += perf_counter() - start
        if "change" in self.methods:
            start = perf_counter()
            ranks = percentile_ticks(raw)
            prev = self.previous_rank if self.previous_rank is not None else ranks[0]
            result["change"] = np.abs(np.diff(ranks, axis=0, prepend=prev[None])).astype(np.float32)
            if commit:
                self.previous_rank = ranks[-1].copy()
            self.state_bytes["change"] = self.last[self.groups[0]].nbytes + ranks[-1].nbytes
            self.map_seconds["change"] += perf_counter() - start
        if self.frame == 0:
            for m in ("temporal", "joint", "change"):
                if m in result:
                    result[m][0] = raw[0]
        return result

    def choose(self, scores, keys, vision_factory):
        n, rem = divmod(len(scores), CELLS)
        if rem or not 1 <= n <= WINDOW or not np.isfinite(scores).all():
            raise ValueError("Invalid KeyDiff window")
        self.calls += 1
        # Freeze BOTH quotas independently, before evaluating any alternative.
        top = np.argsort(-scores, kind="stable")[:BUDGET]
        aq = np.bincount(top[:ANCHORS] // CELLS, minlength=n)
        eq = np.bincount(top[ANCHORS:] // CELLS, minlength=n)
        maps = self.maps(scores.reshape(n, CELLS), keys, vision_factory)
        if not all(np.isfinite(x).all() for x in maps.values()):
            raise ValueError("Nonfinite anchor scores")
        selected, parts = {}, {}
        for m in self.methods:
            start = perf_counter()
            anchors = select_anchors(maps[m], aq)
            first = [f*CELLS + int(i) for f, cells in enumerate(anchors) for i in cells]
            self.anchor_seconds[m] += perf_counter() - start
            for s in self.seeds:
                g = f"{m}-{s}"
                start = perf_counter()
                last = self.last[g] if n == WINDOW else self.last[g].copy()
                extras = []
                for f, cells in enumerate(anchors):
                    stamp = self.frame + f
                    order = permutation(self.video, s, stamp)
                    extra = oldest(last, cells, eq[f], order, stamp)
                    extras.extend((f*CELLS + extra).tolist())
                selected[g] = sorted(first + extras)
                self.oldest_seconds[g] += perf_counter() - start
                if n == WINDOW:
                    parts[g] = (set(first), set(extras))
        if n == WINDOW:
            self.frame += n
            for g, (a, e) in parts.items():
                ref = parts.get("original-" + g.split("-")[1])
                if ref is not None:
                    self.changed["anchors"][g] += len(a - ref[0])
                    self.changed["extras"][g] += len(e - ref[1])
                    self.changed["all"][g] += len((a | e) - (ref[0] | ref[1]))
                self.covered[g].update(i % CELLS for i in e)
                if self.frame % BLOCK == 0:
                    self.totals[g] += len(self.covered[g])
                    self.covered[g].clear()
        return selected

    def diagnostics(self):
        return dict(window_calls=self.calls, complete_windows=self.frame // WINDOW,
                    blocks=self.frame // BLOCK, sum_unique_extra_cells=self.totals,
                    changed=self.changed if "original" in self.methods else None,
                    map_seconds=self.map_seconds, anchor_seconds=self.anchor_seconds,
                    oldest_seconds=self.oldest_seconds, state_bytes=self.state_bytes)
