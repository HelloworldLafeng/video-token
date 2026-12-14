"""Experiment 006: change quotas and anchor scores, keep 002 Oldest fixed."""
import hashlib
from time import perf_counter

import numpy as np

CELLS, ANCHORS, BUDGET, WINDOW, BLOCK = 196, 32, 64, 4, 16
SEEDS = (42, 43, 44)
# (budget source, within-frame anchor score)
ARMS = {
    "key_key": ("key", "key"),
    "key_time": ("key", "time"),
    "uniform_key": ("uniform", "key"),
    "uniform_time": ("uniform", "time"),
    "time_time": ("time", "time"),
}
METHODS = tuple(ARMS)
GROUPS = tuple(f"{m}-{s}" for s in SEEDS for m in METHODS)
SOURCES = ("key", "uniform", "time")


def permutation(video, seed, frame):
    key = f"002:{video}:{seed}:{frame}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    return rng.permutation(CELLS)


def temporal_scores(unit, previous):
    """L2-normalized SigLIP grids. Only the first frame of a video has no predecessor."""
    out = unit[..., 0] * 0
    if previous is None:
        center = unit[0].mean(0)
        previous = center / ((center*center).sum()**0.5 + 1e-12)
    out[0] = 1 - (unit[0] * previous).sum(-1).clip(-1, 1)
    if len(unit) > 1:
        out[1:] = 1 - (unit[1:] * unit[:-1]).sum(-1).clip(-1, 1)
    return out


def global_quota(scores):
    # Raw scores compete across all arrived positions, with no per-frame normalization.
    top = np.argsort(-scores.ravel(), kind="stable")[:BUDGET] // CELLS
    return (np.bincount(top[:ANCHORS], minlength=len(scores)),
            np.bincount(top[ANCHORS:], minlength=len(scores)))


def uniform_quota(n):
    # Continue round-robin across both halves, including a partial 3-frame window.
    frames = np.arange(BUDGET) % n
    return (np.bincount(frames[:ANCHORS], minlength=n),
            np.bincount(frames[ANCHORS:], minlength=n))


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
        self.sources = tuple(s for s in SOURCES if any(ARMS[m][0] == s for m in methods))
        self.need_key = any("key" in ARMS[m] for m in methods)
        self.need_time = any("time" in ARMS[m] for m in methods)
        self.last = {g: np.full(CELLS, -1, dtype=np.int64) for g in self.groups}
        self.previous_vision = None
        self.frame = self.calls = 0
        self.map_seconds = {"key": 0., "time": 0.}
        self.quota_seconds = dict.fromkeys(self.sources, 0.)
        self.anchor_seconds = dict.fromkeys(methods, 0.)
        self.oldest_seconds = dict.fromkeys(self.groups, 0.)
        self.covered = {g: set() for g in self.groups}
        self.totals = dict.fromkeys(self.groups, 0)
        self.state_bytes = {m: self.last[f"{m}-{seeds[0]}"].nbytes for m in methods}
        self.hist = {s: {part: np.zeros(BUDGET+1, dtype=np.int64)
                         for part in ("anchors", "extras", "total")} for s in self.sources}
        self.by_frame = {s: np.zeros((2, WINDOW), dtype=np.int64) for s in self.sources}

    def choose(self, n, key_factory, vision_factory):
        # Factories are lazy. In particular, D and E never call the language model here.
        if not 1 <= n <= WINDOW:
            raise ValueError("Invalid frame count")
        self.calls += 1
        maps = {}
        if self.need_key:
            start = perf_counter()
            maps["key"] = key_factory()
            self.map_seconds["key"] += perf_counter()-start
        if self.need_time:
            start = perf_counter()
            unit = vision_factory()
            score = temporal_scores(unit, self.previous_vision)
            if n == WINDOW:
                # A preview caused by a question never advances the previous-frame cache.
                self.previous_vision = unit[-1].copy() if isinstance(unit, np.ndarray) else unit[-1].clone()
            maps["time"] = score if isinstance(score, np.ndarray) else score.cpu().numpy()
            self.map_seconds["time"] += perf_counter()-start
            for m in self.methods:
                if "time" in ARMS[m]:
                    self.state_bytes[m] = CELLS*(8 + unit.shape[-1]*4)
        if any(v.shape != (n, CELLS) or not np.isfinite(v).all() for v in maps.values()):
            raise ValueError("Invalid score grid")
        quotas = {}
        for source in self.sources:
            start = perf_counter()
            aq, eq = uniform_quota(n) if source == "uniform" else global_quota(maps[source])
            self.quota_seconds[source] += perf_counter()-start
            quotas[source] = aq, eq
            if n == WINDOW:
                self.by_frame[source] += np.stack([aq, eq])
                for part, q in (("anchors", aq), ("extras", eq), ("total", aq+eq)):
                    self.hist[source][part] += np.bincount(q, minlength=BUDGET+1)

        selected = {}
        for m in self.methods:
            budget, scoring = ARMS[m]
            aq, eq = quotas[budget]
            start = perf_counter()
            anchors = select_anchors(maps[scoring], aq)
            first = [f*CELLS + int(i) for f, cells in enumerate(anchors) for i in cells]
            self.anchor_seconds[m] += perf_counter()-start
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
                self.oldest_seconds[g] += perf_counter()-start
                if n == WINDOW:
                    self.covered[g].update(i % CELLS for i in extras)
                    if (self.frame + n) % BLOCK == 0:
                        self.totals[g] += len(self.covered[g])
                        self.covered[g].clear()
        if n == WINDOW:
            self.frame += n
        return selected

    def diagnostics(self):
        return dict(window_calls=self.calls, complete_windows=self.frame // WINDOW,
                    blocks=self.frame // BLOCK, sum_unique_extra_cells=self.totals,
                    quota_hist={s: {k: v.tolist() for k, v in h.items()} for s, h in self.hist.items()},
                    quota_by_frame={s: v.tolist() for s, v in self.by_frame.items()},
                    map_seconds=self.map_seconds, quota_seconds=self.quota_seconds,
                    anchor_seconds=self.anchor_seconds, oldest_seconds=self.oldest_seconds,
                    state_bytes=self.state_bytes)
