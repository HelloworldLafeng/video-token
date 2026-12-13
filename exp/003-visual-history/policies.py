"""Causal visual memory. Only the original selected tokens reach the answer model."""
from copy import deepcopy
import hashlib
from time import perf_counter

import numpy as np

SIDE, ANCHORS, BUDGET, WINDOW, BLOCK = 14, 32, 64, 4, 16
CELLS = SIDE**2
SEEDS = (42, 43, 44)
VISUAL = ("mean", "same", "local")
METHODS = ("oldest", "pre_random", *VISUAL, *("pre_" + m for m in VISUAL))
GROUPS = tuple(f"{m}-{s}" for s in SEEDS for m in METHODS)
# Clip the square to image boundaries. Never wrap from a row end to a row start.
_grid = np.arange(CELLS).reshape(SIDE, SIDE)
_padded = np.pad(_grid, 1, constant_values=CELLS)
NEIGHBORS = np.stack([_padded[i:i+SIDE, j:j+SIDE].ravel()
                      for i in range(3) for j in range(3)], axis=1)
del _grid, _padded


def order(video, seed, frame, stream="002"):
    # Reproduce 002's oldest control and use a separate stream inside the shared pool.
    key = f"{stream}:{video}:{seed}:{frame}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    return rng.permutation(CELLS)


class VisualState:
    def __init__(self, kind, dim):
        self.kind = kind
        if kind == "mean":
            self.mean = np.zeros(dim, dtype=np.float64)
            self.count = 0
        elif kind in ("same", "local"):
            self.grid = np.zeros((CELLS, dim), dtype=np.float32)
            self.valid = np.zeros(CELLS + 1, dtype=bool)  # sentinel always false

    def update(self, x, ids):
        if not len(ids):
            return
        if self.kind == "mean":
            # Average unit vectors, keeping the resultant length for the next update.
            total = self.count + len(ids)
            self.mean += (x[ids].sum(axis=0, dtype=np.float64) - len(ids)*self.mean) / total
            self.count = total
        elif self.kind in ("same", "local"):
            self.grid[ids] = x[ids]
            self.valid[ids] = True

    def similarity(self, x, ids):
        """Return the largest valid cosine (lower ranks first) and actual pair count."""
        if self.kind == "mean":
            norm = np.linalg.norm(self.mean)
            if norm <= 1e-12:
                return np.full(len(ids), -np.inf), 0
            return x[ids] @ (self.mean / norm).astype(np.float32), len(ids)
        sim = np.full(len(ids), -np.inf, dtype=np.float32)
        if self.kind == "same":
            ok = self.valid[ids]
            rows = ids[ok]
            sim[ok] = np.einsum("ij,ij->i", x[rows], self.grid[rows])
            return sim, len(rows)
        neighbors = NEIGHBORS[ids]
        rows, cols = np.nonzero(self.valid[neighbors])
        # Gather only existing pairs. Avoid allocating a dense all-history matrix.
        values = np.einsum("ij,ij->i", x[ids[rows]], self.grid[neighbors[rows, cols]])
        np.maximum.at(sim, rows, values)
        return sim, len(values)


class Policy:
    def __init__(self, method, dim):
        self.method = method
        self.prefilter = method.startswith("pre_")
        self.kind = method.removeprefix("pre_")
        self.visual = VisualState(self.kind, dim) if self.kind in VISUAL else None
        self.last = np.full(CELLS, -1, dtype=np.int64) if self.prefilter or method == "oldest" else None

    def history_bytes(self):
        size = self.last.nbytes if self.last is not None else 0
        if self.kind == "mean":
            size += self.visual.mean.nbytes + 8
        elif self.visual:
            size += self.visual.grid.nbytes + self.visual.valid.nbytes
        return size

    def step(self, x, anchors, k, stamp, random_order, secondary):
        eligible = np.ones(CELLS, dtype=bool)
        eligible[anchors] = False
        ids = random_order[eligible[random_order]]
        if self.last is not None:
            by_age = ids[np.argsort(self.last[ids], kind="stable")]
            # All prefilters replay the identical oldest-only schedule, also in
            # standalone runs. The actual visual state is always policy-specific.
            self.last[anchors] = stamp
            self.last[by_age[:k]] = stamp
            if self.prefilter:
                member = np.zeros(CELLS, dtype=bool)
                member[by_age[:2*k]] = True
                ids = secondary[member[secondary]]
            else:
                ids = by_age
        extra, pairs = ids[:k], 0
        if self.visual is not None:
            if k:
                sim, pairs = self.visual.similarity(x, ids)
                extra = ids[np.argsort(sim, kind="stable")[:k]]
            self.visual.update(x, np.concatenate([anchors, extra]))
        return extra, pairs, len(ids) if self.visual and k else 0


class History:
    def __init__(self, video, methods=METHODS, seeds=SEEDS):
        self.video = video
        self.methods, self.seeds = methods, seeds
        self.groups = [f"{m}-{s}" for s in seeds for m in methods]
        self.states = {}
        self.frame = 0
        self.covered = {g: set() for g in self.groups}
        self.totals = dict.fromkeys(self.groups, 0)
        self.costs = {g: dict(seconds=0.0, pairs=0, candidates=0) for g in self.groups}
        self.window_calls = 0
        self.prepare_seconds = 0.0
        self.need_visual = any(m.removeprefix("pre_") in VISUAL for m in methods)

    def choose(self, scores, vision):
        n, rem = divmod(len(scores), CELLS)
        if rem or not 1 <= n <= WINDOW:
            raise ValueError("Invalid window")
        if self.need_visual and (vision is None or vision.shape[:2] != (n, CELLS)):
            raise ValueError("Expected normalized frame grids")
        if not self.states:
            dim = vision.shape[-1] if vision is not None else 0
            self.states = {f"{m}-{s}": Policy(m, dim) for s in self.seeds for m in self.methods}
        self.window_calls += 1
        ranked = np.argsort(-scores, kind="stable")[:BUDGET]
        top = ranked[:ANCHORS]
        quotas = np.bincount(ranked[ANCHORS:] // CELLS, minlength=n)
        anchor_cells = [top[top // CELLS == f] % CELLS for f in range(n)]
        selected = {}
        for seed in self.seeds:
            for method in self.methods:
                g = f"{method}-{seed}"
                cost = self.costs[g]
                start = perf_counter()
                state = self.states[g] if n == WINDOW else deepcopy(self.states[g])
                ids = top.tolist()
                for f, k in enumerate(quotas):
                    t = self.frame + f
                    priority = order(self.video, seed, t)
                    secondary = order(self.video, seed, t, "003") if state.prefilter else None
                    x = vision[f] if vision is not None else None
                    extra, pairs, candidates = state.step(x, anchor_cells[f], k, t, priority, secondary)
                    ids.extend((f*CELLS + extra).tolist())
                    cost["pairs"] += pairs
                    cost["candidates"] += candidates
                selected[g] = sorted(ids)
                cost["seconds"] += perf_counter() - start
                if n == WINDOW:
                    self.covered[g].update(i % CELLS for i in ids[ANCHORS:])
                    if (self.frame + n) % BLOCK == 0:
                        self.totals[g] += len(self.covered[g])
                        self.covered[g].clear()
        if n == WINDOW:
            self.frame += n
        return selected

    def diagnostics(self):
        return dict(blocks=self.frame // BLOCK, sum_unique_extra_cells=self.totals,
                    window_calls=self.window_calls, prepare_seconds=self.prepare_seconds,
                    history_bytes={g: state.history_bytes() for g, state in self.states.items()},
                    costs=self.costs)
