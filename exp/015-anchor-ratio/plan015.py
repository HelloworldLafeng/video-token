"""Only the Anchor / Oldest split varies. The full 014 run stays read-only."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"014-auto8"))
from plan014 import METHODS, OURS, NVIDEOS, NQUESTIONS, Run, fingerprint, ovo, require, save
from verify014 import require_full

CODE14 = "2d0b7bb01094a79279fc5b875a39f9d2988a0284"
REFERENCE = 32
TRIALS = (16, 48)
BUDGET = 64
POLICY = HERE.parent / "006-budget-allocation/policies.py"


def policy_for(n):
    require(n in (*TRIALS, REFERENCE), "Unknown split")
    # global_quota reads ANCHORS from its defining module. Give this arm an isolated
    # namespace, so the imported 006/007 policy and 014 baseline always stay at 32.
    spec = importlib.util.spec_from_file_location(f"policy015_{n}", POLICY)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    require((policy.ANCHORS, policy.BUDGET, policy.WINDOW) == (REFERENCE, BUDGET, 4),
            "Original selection policy changed")
    policy.ANCHORS = n
    return policy


class Study:
    def __init__(self, code):
        self.base = Run(CODE14)
        self.name = f"ovo-rt-bt-full-fps0.5-auto8-split-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "015" / self.name
        self.target = HERE / "results" / (self.name+".json")
        self.config = dict(experiment="015", code=code, reference_code=CODE14,
                           reference_file=self.base.target.name, reference_identity=self.base.identity,
                           anchor_counts=list(TRIALS), baseline=REFERENCE, budget=BUDGET,
                           common={k:v for k,v in self.base.config["methods"][OURS].items() if k != "anchors"},
                           fps=self.base.fps,
                           decoder=self.base.config["decoder"], seed=ovo.SEED,
                           videos=self.base.videos, panel_indices=sorted(self.base.panel))
        self.arms = {n: self.make_arm(n) for n in TRIALS}

    def make_arm(self, n):
        require(n in TRIALS, "Only the two added splits can run")
        # Retain the same 014 input checks and E-only validation for each arm.
        arm = copy.copy(self.base)
        arm.root = self.root/f"anchor-{n}"
        arm.config = dict(self.config, anchors=n, oldest=BUDGET-n,
                          methods={OURS: dict(self.config["common"], anchors=n, oldest=BUDGET-n)})
        arm.identity = fingerprint(arm.config)
        return arm

    def initialize(self, create=False):
        self.base.initialize()
        self.verification = require_full(self.base)
        ref = json.loads(self.base.target.read_text(encoding="utf8"))
        require(ref["config"] == self.base.config and ref["verification"] == self.verification
                and set(ref["table"]) == set(METHODS) and ref["questions"] == NQUESTIONS,
                "Complete 014 first. Its inputs and configuration must match.")
        self.reference = ref["table"][OURS]
        require(not self.base.missing(OURS), "Missing 014 per-video Ours checkpoints")
        for arm in self.arms.values():
            arm.verified = self.base.verified
            arm.initialize(create=create)

    def check_row(self, n, i, row):
        require(n in TRIALS and row["anchors"] == n and row["oldest"] == BUDGET-n,
                "Wrong split in video checkpoint")
        counts = row["counts_by_frame"]
        windows = row["frames"]//4
        require(len(counts) == 2 and all(len(c) == 4 for c in counts)
                and list(map(sum, counts)) == [n*windows, (BUDGET-n)*windows],
                "Wrong Anchor or Oldest allocation")
        baseline = self.base.read(OURS, i)
        # Ordered top-64 frame IDs stay fixed. Recent-3 deduplication, LF count
        # and total LM lengths must therefore also agree on every question.
        keys = ("id", "prefix", "base_tokens", "extra_tokens", "visual_tokens", "added",
                "nonempty_frames", "inputs", "input_tokens")
        for q, orig in zip(row["questions"], baseline["questions"], strict=True):
            require(all(q[k] == orig[k] for k in keys), f"Length/prefix mismatch at {q['id']}")
        return row

    def read(self, n, i):
        return self.check_row(n, i, self.arms[n].read(OURS, i))
