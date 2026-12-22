"""Change only sparse positions per four-frame window. No model imports."""
import copy
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "018-anchor-endpoints"))
from plan018 import CODE14, REFERENCE_HASH
from plan015 import policy_for as split_policy
from plan014 import DECODER, NFRAMES, NQUESTIONS, NVIDEOS, OURS, PREFIX, Run, fingerprint, ovo, require, save, study
from verify014 import require_full, verify

REFERENCE = 64
TRIALS = (16, 32, 128)
BUDGETS = tuple(sorted((*TRIALS, REFERENCE)))
WINDOW, MAX_WINDOWS, RECENT, CELLS = 4, 64, 3, 196


def policy_for(budget):
    """Use 015's private copy of 006. Even the histogram sizes depend on BUDGET."""
    require(budget in BUDGETS, "Unknown sparse budget")
    policy = split_policy(REFERENCE // 2)
    require(policy.CELLS == CELLS and budget <= CELLS, "Invalid grid or preview budget")
    policy.BUDGET, policy.ANCHORS = budget, budget // 2
    return policy


def check_layout(q, budget):
    # A partial preview occupies one window. Recent-3 replaces overlapping sparse rows.
    n = q["frames"]
    require(isinstance(n, int) and n > 0, "Empty prefix")
    windows = min(MAX_WINDOWS, (n + WINDOW - 1) // WINDOW)
    base = windows * budget
    dense = min(n, RECENT) * CELLS
    extra, visual = q["extra_tokens"], q["visual_tokens"]
    require(q["base_tokens"] == base and isinstance(extra, int) and 0 <= extra <= dense
            and dense <= visual == base + extra <= min(n * CELLS, base + dense)
            and len(q["base_positions_sha256"]) == 64, f"Bad visual counts at {q['id']}")
    # For a preview all its positions are within the dense tail. It remains possible
    # for an older sampled window to overlap the tail as well.
    if n % WINDOW:
        require(dense - extra >= budget, "Preview was not deduplicated")
    count = q["nonempty_frames"]
    require(min(n, RECENT) <= count <= min(n, MAX_WINDOWS * WINDOW + RECENT)
            and q["added"] == count - 1
            and q["inputs"] == visual + q["added"] < q["input_tokens"],
            f"Bad frame boundaries or prompt length at {q['id']}")


class BudgetArm(Run):
    """Keep 014 replay/paths but validate against this budget, never change 007 globals."""
    def __init__(self, study_run, budget):
        require(budget in TRIALS, "Budget 64 is read-only")
        base = study_run.base
        self.budget = budget
        self.root = study_run.root / f"budget-{budget}"
        self.videos, self.items, self.panel = base.videos, base.items, base.panel
        self.expected, self.verified = base.expected, {}
        self.config = dict(study_run.config, budget=budget, anchors=budget//2, sweep=budget//2)
        self.identity = fingerprint(self.config)

    def validate(self, method, i, row):
        require(method == OURS and row["method"] == method and row["arm"] == "E"
                and row["run"] == self.identity and row["video"] == self.videos[i],
                f"Wrong budget, video or readout at video {i}")
        ref = self.verified[i]
        qa = row["questions"]
        require(row["input_digest"] == ref["digest"] and row["decoder"] == DECODER
                and row["frames"] == self.expected[i] == qa[-1]["frames"]
                and [{k:q[k] for k in PREFIX} for q in qa] == ref["prefixes"]
                and row["single_readouts"] == len(qa), f"Wrong input or pass count at video {i}")
        for q, original in zip(qa, self.items[self.videos[i]], strict=True):
            check_layout(q, self.budget)
            require(all(q[k] == original[k] for k in ("id", "time", "answer", "task"))
                    and q["prediction"] == study.choice(ovo.letters(original), q["logits"])
                    and 0 <= q["last_pts"] <= q["time"] and 0 <= q["flush_s"] <= q["response_s"] < math.inf,
                    f"Wrong question or response at {q['id']}")
        read_s = sum(q["response_s"] - q["flush_s"] for q in qa)
        require(0 < row["compression_s"] == row["kv_s"] <= row["write_s"]
                and 0 <= row["decode_s"] and 0 < read_s
                and row["decode_s"] + row["write_s"] + read_s <= row["wall_s"] + 1e-5 < math.inf
                and row["gpu"] and row["gpu_class"] in ("idle", "shared") and math.isfinite(row["min_free_mib"])
                and row["reserved_panel"] == (i in self.panel) and row["peak_reserved_bytes"] >= row["peak_bytes"] > 0,
                "Invalid stage timings or GPU accounting")
        return row


class Study:
    def __init__(self, code):
        self.base = Run(CODE14)
        ref = json.loads(self.base.target.read_text(encoding="utf8"))
        require(fingerprint(ref) == REFERENCE_HASH and ref["config"] == self.base.config
                and ref["questions"] == NQUESTIONS and ref["videos"] == NVIDEOS,
                "Unexpected 014 report or protocol")
        self.reference = ref["table"][OURS]
        self.expected_check = ref["verification"]
        self.name = f"ovo-rt-bt-full-fps0.5-auto8-budget-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "019" / self.name
        self.target = HERE / "results" / (self.name + ".json")
        params = dict(self.base.config["methods"][OURS])
        require(params.pop("budget") == REFERENCE and params.pop("anchors") == REFERENCE//2
                and (params["window"], params["cells"], params["max_windows"], params["recent_frames"],
                     params["seed"]) == (WINDOW, CELLS, MAX_WINDOWS, RECENT, 42), "014 selection changed")
        self.config = dict(experiment="019", code=code, reference_code=CODE14,
                           reference_file=self.base.target.name, reference_sha256=REFERENCE_HASH,
                           budgets=list(BUDGETS), measured_budgets=list(TRIALS), baseline=REFERENCE,
                           anchor_fraction=0.5, common=params,
                           **{k: self.base.config[k] for k in (
                               "model", "model_revision", "dataset_revision", "annotation_revision",
                               "annotation_sha256", "precision", "fps", "decoder", "chunk", "seed",
                               "videos", "panel_indices", "torch", "transformers")})
        self.arms = {b: BudgetArm(self, b) for b in TRIALS}

    def initialize(self, create=False):
        # Reuse the server checks if possible. On a fresh clone rebuild only CPU checks
        # in 019, keeping 014's identity so its content digest can be compared directly.
        inputs = copy.copy(self.base)
        try:
            checked = require_full(inputs)
            source = "014"
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            inputs.root = self.root / "inputs"
            if create:
                print("Rechecking AUTO-8 inputs under 019. No 014 inference.", flush=True)
                verify(inputs)
            checked = require_full(inputs)
            source = "019"
        require(all(checked[k] == self.expected_check[k] for k in ("digest", "videos", "frames", "questions"))
                and checked["frames"] == NFRAMES, "Input content differs from 014")
        self.verification = dict(checked, source=source)
        self.base.verified = inputs.verified
        for arm in self.arms.values():
            arm.verified = inputs.verified
            arm.initialize(create=create)

    def check_row(self, budget, i, row):
        require(budget in TRIALS and row["budget"] == budget, "Wrong budget in checkpoint")
        counts = row["counts_by_frame"]
        full = row["frames"] // WINDOW
        previews = {q["frames"] for q in row["questions"] if q["frames"] % WINDOW}
        require(len(counts) == 2 and all(len(c) == WINDOW and min(c) >= 0
                                        and sum(c) == full * (budget//2) for c in counts)
                and row["selection_calls"] == full + len(previews), "Invalid split or preview count")
        # Only the prompt length and visible prefix are invariant. LF counts and
        # the overlap with recent dense frames can change with the sparse budget.
        if self.base.path(OURS, i).is_file():
            original = self.base.read(OURS, i)
            for q, old in zip(row["questions"], original["questions"], strict=True):
                require(all(q[k] == old[k] for k in PREFIX)
                        and old["prediction"] == self.reference["predictions_by_id"][q["id"]]
                        and q["input_tokens"] - q["inputs"] == old["input_tokens"] - old["inputs"],
                        f"014 prefix, prediction or prompt mismatch at {q['id']}")
        return row

    def read(self, budget, i):
        return self.check_row(budget, i, self.arms[budget].read(OURS, i))
