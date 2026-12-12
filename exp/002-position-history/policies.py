"""Question-blind position policies for one video, with speculative partial windows."""
import hashlib

import numpy as np

CELLS, ANCHORS, BUDGET, WINDOW = 196, 32, 64, 4
SEEDS = (42, 43, 44)
METHODS = ("fixed", "fresh", "oldest")
GROUPS = tuple(f"{method}-{seed}" for seed in SEEDS for method in METHODS)
BLOCK = 16  # sampled frames per disjoint diagnostic block


def permutation(video, seed, frame):
    # Stateless RNG: shards, restarts and question times cannot advance the stream.
    key = f"002:{video}:{seed}:{frame}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    return rng.permutation(CELLS)


class PositionHistory:
    def __init__(self, video):
        self.video = video
        self.fixed = {s: permutation(video, s, 0) for s in SEEDS}
        self.last = {s: np.full(CELLS, -1, dtype=np.int64) for s in SEEDS}
        self.frame = 0
        self.covered = {g: set() for g in GROUPS}
        self.totals = dict.fromkeys(GROUPS, 0)

    def choose(self, scores):
        """Commit only complete windows. Queries in mid-window get a private preview."""
        n, rem = divmod(len(scores), CELLS)
        if rem or not 1 <= n <= WINDOW:
            raise ValueError("Invalid visual grid size")
        ranked = np.argsort(-scores, kind="stable")[:BUDGET]
        anchors = ranked[:ANCHORS]
        quotas = np.bincount(ranked[ANCHORS:] // CELLS, minlength=n)
        kept = {g: anchors.tolist() for g in GROUPS}
        for seed in SEEDS:
            last = self.last[seed].copy()
            for f, quota in enumerate(quotas):
                stamp = self.frame + f
                start = f * CELLS
                cells = anchors[anchors // CELLS == f] - start
                available = np.ones(CELLS, dtype=bool)
                available[cells] = False
                fresh = permutation(self.video, seed, stamp)
                pool = fresh[available[fresh]]
                fixed = self.fixed[seed]
                # Stable sorting preserves the fresh random priority within ties.
                oldest = pool[np.argsort(last[pool], kind="stable")[:quota]]
                for method, extra in zip(METHODS, (fixed[available[fixed]][:quota],
                                                   pool[:quota], oldest)):
                    kept[f"{method}-{seed}"].extend((start + extra).tolist())
                # Update even on frames with no supplemental quota.
                last[cells] = stamp
                last[oldest] = stamp
            if n == WINDOW:
                self.last[seed] = last

        if n == WINDOW:
            self.frame += n
            for g, ids in kept.items():
                self.covered[g].update(i % CELLS for i in ids[ANCHORS:])
                if self.frame % BLOCK == 0:
                    self.totals[g] += len(self.covered[g])
                    self.covered[g].clear()
        return {g: sorted(ids) for g, ids in kept.items()}

    def coverage(self):
        return {"blocks": self.frame // BLOCK, "sum_unique_extra_cells": self.totals.copy()}
