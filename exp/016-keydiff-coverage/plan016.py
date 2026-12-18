"""Inherit only the 002 roster, protocol and position policies, not its scoring rule."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "002-position-history"
sys.path.insert(1, str(PREV))
import protocol as previous
from protocol import DATASET, FPS, MAX_WINDOWS, ROOT, save
from policies import (ANCHORS, BLOCK, BUDGET, CELLS, GROUPS as SEEDED, METHODS as RANDOMIZED,
                      SEEDS, WINDOW, PositionHistory)

REFERENCE = PREV / "results/streamingbench-excl332-8eaaad5753.json"
SIDE = 14
METHODS = ("top64", *RANDOMIZED)
GROUPS = ("top64", *SEEDED)
TRACE_ROWS = ("anchors", *GROUPS)
NAMES = dict(top64="KeyDiff Top-64", fixed="Top-32 + Fixed Random-32",
             fresh="Top-32 + Fresh Random-32", oldest="Top-32 + Oldest-32")
SCORING = dict(name="KeyDiff scoring adapted to visual token selection",
               keys="last layer post-RoPE visual K, visible window only, no text",
               anchor="raw mean per KV head over visual positions",
               importance="mean across KV heads of negative cosine, FP32, eps=1e-8",
               tie="stable descending score then frame and raster order",
               paper="https://papers.neurips.cc/paper_files/paper/2025/file/0907335ecf28faf15be54485dbcbe70e-Paper-Conference.pdf#page=5")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def group_names(method):
    return ("top64",) if method == "top64" else tuple(f"{method}-{s}" for s in SEEDS)


class Run(previous.Run):
    def __init__(self, revision, limit=None):
        super().__init__(revision, limit)
        ref = json.loads(REFERENCE.read_text(encoding="utf8"))["protocol"]
        fields = ("dataset_revision", "annotation_sha256", "model_revision", "fps", "budget",
                  "anchors", "grid_cells", "max_windows", "window", "seeds", "precision", "exclusions")
        require(all(self.config[k] == ref[k] for k in fields), "StreamingBench/002 protocol drift")
        require((CELLS, WINDOW, BUDGET, ANCHORS, BLOCK, FPS, MAX_WINDOWS) == (196,4,64,32,16,2,64),
                "Unexpected coverage protocol")
        self.name = f"streamingbench-{self.config['scope']}-keydiff-{revision[:10]}"
        self.out = ROOT / "assets/runs/016" / self.name
        self.result = HERE / "results" / (self.name+".json") if self.full else self.out/"smoke.json"
        self.config.update(experiment="016", scoring=SCORING, methods=list(METHODS),
                           groups=list(GROUPS), trace_rows=list(TRACE_ROWS),
                           quotas="per-frame counts of ranks 33-64 in the visible window",
                           random_priority="002: fixed per video or redrawn per frame",
                           coverage="disjoint complete 16-frame blocks, (y,x) = divmod(cell,14)",
                           readouts_per_question=len(GROUPS), reference_protocol=REFERENCE.name)
        self.identity = hashlib.sha256(json.dumps(self.config,sort_keys=True).encode()).hexdigest()

    def trace_path(self, video):
        return self.path(video).with_suffix(".npz")

    def done(self, video):
        return self.path(video).is_file() and self.trace_path(video).is_file()

    def pending(self):
        return [v for v in self.videos if not self.done(v)]

    def validate(self, video, record):
        require(record["run"] == self.identity and record["video"] == video
                and record["trace"] == self.trace_path(video).name and len(record["sha256"]) == 64
                and record["frames"] > 0 and record["blocks"] == record["frames"]//BLOCK
                and record["forwards"] == len(self.items[video])*len(GROUPS), f"Invalid record: {video}")
        for q,ref in zip(record["questions"], self.items[video], strict=True):
            labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(ref["options"])]
            require(all(q[k] == ref[k] for k in ("id","task","time","frames","answer"))
                    and ref["answer"] in list(labels) and set(q["predictions"]) == set(GROUPS)
                    and set(q["predictions"].values()) <= set(labels)
                    and 0 < q["seen"] <= record["frames"] and 0 <= q["last_pts"] <= q["time"]
                    and len(q["window_ends"]) == min(MAX_WINDOWS,(q["seen"]+WINDOW-1)//WINDOW)
                    and sorted(set(q["window_ends"])) == q["window_ends"] and q["window_ends"][-1] == q["seen"],
                    f"Invalid prediction or prefix: {video} {q['id']}")
        require(record["questions"][-1]["seen"] == record["frames"], "Extra frames after last question")
        return record
