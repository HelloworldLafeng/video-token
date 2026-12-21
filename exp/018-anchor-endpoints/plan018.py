"""018 replays just the two endpoints. 014 predictions and timings are read-only."""
import copy
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "015-anchor-ratio"))
from plan015 import BUDGET, CODE14, REFERENCE, NQUESTIONS, NVIDEOS, OURS, Run, fingerprint, ovo, require, save
from plan014 import NFRAMES
from verify014 import require_full, verify
from cues import CELLS, WINDOW, oldest, permutation, temporal_scores

TRIALS = (64, 0)
REFERENCE_HASH = "5e726752fffb2f8382b9e0481064f656d2a917e64b0e99309fb5e1583afc7739"
LAYOUT = ("id", "time", "frames", "last_pts", "prefix", "base_tokens", "extra_tokens",
          "visual_tokens", "added", "nonempty_frames", "inputs", "input_tokens")


class EndpointHistory:
    """007 VisualMemory interface. Both endpoints use the same top-64 frame counts."""
    def __init__(self, video, anchors):
        require(anchors in TRIALS, "018 may only run 64+0 or 0+64")
        self.video, self.anchors = video, anchors
        self.groups = ["endpoint"]
        self.frame = 0
        self.previous = None
        self.last = np.full(CELLS, -1, dtype=np.int64) if anchors == 0 else None
        self.quotas = []

    def choose(self, n, key_factory, vision_factory):
        require(1 <= n <= WINDOW, "Invalid frame count")
        unit = vision_factory()
        scores = temporal_scores(unit, self.previous)
        scores = scores if isinstance(scores, np.ndarray) else scores.cpu().numpy()
        require(scores.shape == (n, CELLS) and np.isfinite(scores).all(), "Bad temporal scores")
        top = np.argsort(-scores.ravel(), kind="stable")[:BUDGET]
        quota = np.bincount(top // CELLS, minlength=n)
        if self.anchors == BUDGET:
            keep = top.tolist()
        else:
            # Discard the coordinates, not the counts. A preview writes only to a private copy.
            last = self.last if n == WINDOW else self.last.copy()
            keep = []
            empty = np.empty(0, dtype=np.int64)
            for f, count in enumerate(quota):
                if count:
                    stamp = self.frame + f
                    order = permutation(self.video, ovo.SEED, stamp)
                    cells = oldest(last, empty, count, order, stamp)
                    keep.extend((f * CELLS + cells).tolist())
        require(len(set(keep)) == len(keep) == BUDGET, "Expected 64 distinct positions")
        self.quotas.append([self.frame + n, *quota.tolist()])
        if n == WINDOW:
            self.previous = unit[-1].copy() if isinstance(unit, np.ndarray) else unit[-1].clone()
            self.frame += n
        return {"endpoint": sorted(keep)}


def same_layout(row, ref):
    for q, original in zip(row["questions"], ref["questions"], strict=True):
        require(all(q[k] == original[k] for k in LAYOUT), f"Prefix or length mismatch at {q['id']}")


def check_quotas(row):
    # Full windows plus exactly one preview at each distinct partial question prefix.
    ends = set(range(WINDOW, row["frames"] + 1, WINDOW))
    ends.update(q["frames"] for q in row["questions"])
    for expected, (end, *counts) in zip(sorted(ends), row["quotas"], strict=True):
        require(end == expected and len(counts) == (end - 1) % WINDOW + 1
                and all(isinstance(c, int) and c >= 0 for c in counts) and sum(counts) == BUDGET,
                f"Invalid frame quotas at sample {expected}")


class Study:
    def __init__(self, code):
        self.base = Run(CODE14)
        ref = json.loads(self.base.target.read_text(encoding="utf8"))
        require(fingerprint(ref) == REFERENCE_HASH and ref["config"] == self.base.config
                and ref["questions"] == NQUESTIONS and ref["videos"] == NVIDEOS,
                "Unexpected 014 report or protocol")
        self.reference = ref["table"][OURS]
        self.expected_check = ref["verification"]
        self.name = f"ovo-rt-bt-full-fps0.5-auto8-endpoints-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "018" / self.name
        self.target = HERE / "results" / (self.name + ".json")
        common = dict(self.base.config["methods"][OURS])
        require(common.pop("anchors") == REFERENCE and common["budget"] == BUDGET
                and (WINDOW, CELLS, BUDGET, ovo.SEED) == (4, 196, 64, 42), "014 selection changed")
        self.config = dict(experiment="018", code=code, reference_code=CODE14,
                           reference_file=self.base.target.name, reference_sha256=REFERENCE_HASH,
                           anchor_counts=list(TRIALS), baseline=REFERENCE, budget=BUDGET,
                           allocation="frame counts of stable global temporal top-64",
                           common=common, **{k: self.base.config[k] for k in (
                               "model", "model_revision", "dataset_revision", "annotation_revision",
                               "annotation_sha256", "precision", "fps", "decoder", "chunk", "seed",
                               "videos", "panel_indices", "torch", "transformers")})
        self.arms = {n: self.make_arm(n) for n in TRIALS}

    def make_arm(self, n):
        require(n in TRIALS, "014 is read-only")
        arm = copy.copy(self.base)
        arm.root = self.root / f"anchor-{n}"
        arm.config = dict(self.config, anchors=n, oldest=BUDGET-n,
                          selection="top64" if n else "oldest within frame")
        arm.identity = fingerprint(arm.config)
        return arm

    def initialize(self, create=False):
        # Reuse the server checks if possible. On a fresh clone rebuild only CPU checks
        # in 018, keeping 014's identity so its content digest can be compared directly.
        inputs = copy.copy(self.base)
        try:
            checked = require_full(inputs)
            source = "014"
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            inputs.root = self.root / "inputs"
            if create:
                print("Rechecking AUTO-8 inputs under 018. No 014 inference.", flush=True)
                verify(inputs)
            checked = require_full(inputs)
            source = "018"
        require(all(checked[k] == self.expected_check[k] for k in ("digest", "videos", "frames", "questions"))
                and checked["frames"] == NFRAMES, "Input content differs from 014")
        self.verification = dict(checked, source=source)
        self.base.verified = inputs.verified
        for arm in self.arms.values():
            arm.verified = inputs.verified
            arm.initialize(create=create)

    def check_row(self, n, i, row):
        require(n in TRIALS and row["anchors"] == n and row["oldest"] == BUDGET-n,
                "Wrong endpoint in checkpoint")
        check_quotas(row)
        if self.base.path(OURS, i).is_file():
            original = self.base.read(OURS, i)
            same_layout(row, original)
            predictions = self.reference["predictions_by_id"]
            require(all(q["prediction"] == predictions[q["id"]] for q in original["questions"]),
                    "014 checkpoint and published predictions differ")
        if n == 0:
            other = self.arms[BUDGET].read(OURS, i)
            require(row["quotas"] == other["quotas"], f"Frame allocations differ for video {i}")
            same_layout(row, other)
        return row

    def read(self, n, i):
        return self.check_row(n, i, self.arms[n].read(OURS, i))
