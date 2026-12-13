"""Scalar KeyDiff signals and causal age-based refresh for experiment 004."""
from copy import deepcopy
import hashlib
from time import perf_counter

import numpy as np

CELLS, ANCHORS, BUDGET, WINDOW, BLOCK = 196, 32, 64, 4, 16
SEEDS = (42, 43, 44)
METHODS = ("oldest", "current", "previous", "selected", "dynamic")
GROUPS = tuple(f"{method}-{s}" for s in SEEDS for method in METHODS)
WEIGHT = 2
# Exact fixed-point ranks avoid order changes from rounding equal priorities.
UNIT = 2 * (CELLS - 1)


def percentile_ticks(frames):
    """Frame-local midrank in [0, UNIT]. Tied raw scores have identical ranks."""
    ranks = np.empty(frames.shape, dtype=np.int32)
    for out, x in zip(ranks, frames):
        ordered = np.sort(x)
        out[:] = ordered.searchsorted(x, "left") + ordered.searchsorted(x, "right") - 1
    return ranks


def permutation(video, seed, frame):
    # Common tie-breaking across methods. Matches 002 exactly.
    key = f"002:{video}:{seed}:{frame}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    return rng.permutation(CELLS)


class RefreshSignal:
    """B uses current rank, C/E the last observed rank, D the last admitted rank."""
    def __init__(self, method):
        self.method = method
        self.reference = (np.zeros(CELLS, dtype=np.int32)
                          if method in ("previous", "selected", "dynamic") else None)

    def measure(self, ranks):
        if self.method == "oldest":
            return 0
        if self.method == "current":
            return ranks
        return np.abs(ranks - self.reference)

    def observe(self, ranks, chosen):
        if self.method == "selected":
            self.reference[chosen] = ranks[chosen]
        elif self.reference is not None:
            self.reference[:] = ranks


class AgePolicy:
    """A-D retain elapsed time. Only E carries the correction across frames."""
    def __init__(self, method, weight=WEIGHT):
        if method not in METHODS:
            raise ValueError(method)
        self.signal = RefreshSignal(method)
        self.age = np.full(CELLS, -1, dtype=np.int32)
        self.dynamic = method == "dynamic"
        self.weight = weight

    def state_bytes(self):
        ref = self.signal.reference
        return self.age.nbytes + (0 if ref is None else ref.nbytes)

    def step(self, ranks, anchors, quota, order):
        # All unseen cells tie above all seen cells. Their score has no effect
        # until after admission, so a missing reference cannot fake a change.
        unseen = self.age < 0
        delta = self.signal.measure(ranks)
        self.age += UNIT
        priority = self.age + self.weight * delta
        if self.dynamic:
            self.age[:] = priority
        self.age[unseen] = -1
        priority[unseen] = np.iinfo(np.int32).max

        available = np.ones(CELLS, dtype=bool)
        available[anchors] = False
        candidates = order[available[order]]
        extra = candidates[np.argsort(-priority[candidates], kind="stable")[:quota]]
        chosen = np.concatenate((anchors, extra))
        self.age[chosen] = 0
        self.signal.observe(ranks, chosen)
        return extra


class History:
    def __init__(self, video, methods=METHODS, seeds=SEEDS):
        self.video, self.methods, self.seeds = video, methods, seeds
        self.groups = [f"{m}-{s}" for s in seeds for m in methods]
        self.states = {f"{m}-{s}": AgePolicy(m) for s in seeds for m in methods}
        self.frame = self.calls = 0
        self.seconds = dict.fromkeys(self.groups, 0.0)
        self.rank_seconds = 0.0
        self.covered = {g: set() for g in self.groups}
        self.totals = dict.fromkeys(self.groups, 0)
        self.changed = dict.fromkeys(self.groups, 0)

    def choose(self, scores):
        n, rem = divmod(len(scores), CELLS)
        if rem or not 1 <= n <= WINDOW or not np.isfinite(scores).all():
            raise ValueError("Invalid KeyDiff window")
        self.calls += 1
        ranked = np.argsort(-scores, kind="stable")[:BUDGET]
        top = ranked[:ANCHORS]
        quotas = np.bincount(ranked[ANCHORS:] // CELLS, minlength=n)
        cells = [top[top // CELLS == f] % CELLS for f in range(n)]
        ranks = [None] * n
        if any(m != "oldest" for m in self.methods):
            start = perf_counter()
            ranks = percentile_ticks(scores.reshape(n, CELLS))
            self.rank_seconds += perf_counter() - start

        selected = {}
        for s in self.seeds:
            for method in self.methods:
                g = f"{method}-{s}"
                start = perf_counter()
                # A question mid-window sees only arrived frames and cannot
                # add a second aging step when the full window is committed.
                state = self.states[g] if n == WINDOW else deepcopy(self.states[g])
                ids = top.tolist()
                for f in range(n):
                    order = permutation(self.video, s, self.frame + f)
                    extra = state.step(ranks[f], cells[f], quotas[f], order)
                    ids.extend((f*CELLS + extra).tolist())
                selected[g] = sorted(ids)
                self.seconds[g] += perf_counter() - start

        if n == WINDOW:
            self.frame += n
            anchors = set(top.tolist())
            for g, ids in selected.items():
                control = selected.get("oldest-" + g.split("-")[1])
                if control is not None:
                    # Shared anchors cancel; compare full (frame, cell) IDs.
                    self.changed[g] += len(set(ids).difference(control))
                self.covered[g].update(i % CELLS for i in ids if i not in anchors)
                if self.frame % BLOCK == 0:
                    self.totals[g] += len(self.covered[g])
                    self.covered[g].clear()
        return selected

    def diagnostics(self):
        return dict(window_calls=self.calls, complete_windows=self.frame // WINDOW,
                    blocks=self.frame // BLOCK, sum_unique_extra_cells=self.totals,
                    different_from_oldest=self.changed if "oldest" in self.methods else None,
                    rank_seconds=self.rank_seconds, selector_seconds=self.seconds,
                    history_bytes={g: policy.state_bytes() for g, policy in self.states.items()})
