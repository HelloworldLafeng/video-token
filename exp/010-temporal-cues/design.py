"""010 keeps the 009 roster and D readout. No dependency on a GPU for reporting."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP9 = HERE.parent / "009-d-timing"
sys.path.insert(1, str(EXP9))
from timing_run import TimingRun, BASE_METHOD, ovo, require, save, study

CODE9 = "8bc6d6c56cfff6bc1489774eff07d8204927a24c"
REF = EXP9 / "results" / "ovo-rt-bt-full-fps0.5-D-8bc6d6c56c.json"
ARMS = {
    "E": "D + one text LF between nonempty frames",
    "F": "D + floor(first PTS)s: before each sparse 4-frame window and each dense recent frame",
    "G": "D + descending luminance gradient for equal Oldest timestamps; random secondary tie",
}


class Experiment(ovo.Run):
    def __init__(self, revision, limit=None):
        self.old = TimingRun(CODE9)
        self.reference = json.loads(REF.read_text(encoding="utf8"))
        require(self.old.config == self.reference["config"], "009 configuration changed")
        require(limit is None or 1 <= limit <= len(self.old.videos), "Bad LIMIT_VIDEOS")
        self.items, self.fps = self.old.items, self.old.fps
        self.videos = self.old.videos[:limit]
        self.full = limit is None
        self.asi = {i for i,v in enumerate(self.videos) if any(q["task"] == "ASI" for q in self.items[v])}
        scope = "full" if self.full else f"first-{limit}"
        self.name = f"ovo-rt-bt-{scope}-fps0.5-EFG-{revision[:10]}"
        self.root = ovo.ASSETS / "runs" / "010" / self.name
        self.target = HERE / "results" / (self.name + ".json") if self.full else self.root / "smoke.json"
        self.config = dict(self.old.previous.config, experiment="010", code=revision, videos=self.videos,
                           scope=scope, baseline_code=CODE9, baseline_file=REF.name,
                           readouts=ARMS, common=study.VARIANTS["D"], lf_id=198, gradient="PIL L, bilinear 224, L1",
                           read_order="rotate by video index and question index", bootstrap=2000)
        self.identity = ovo.digest(json.dumps(self.config, sort_keys=True).encode())

    def file(self, i):
        return self.path(BASE_METHOD, i)

    def pending(self):
        return [i for i in range(len(self.videos)) if not self.file(i).is_file()]

    def validate(self, method, i, row):
        super().validate(method, i, row)
        require(method == BASE_METHOD and row["forwards"] == 3*len(row["questions"]), "Unexpected LM count")
        require(row["complete_windows"] == row["frames"]//4 and
                0 <= row["changed_extras"] <= row["complete_windows"]*32, "Bad G selection counters")
        for a, ref in zip(row["questions"], self.items[self.videos[i]]):
            group = a["variants"]
            require(set(group) == set(ARMS) and a["prediction"] == group["E"]["prediction"], "Bad arm set")
            n = a["frames"]
            require(group["E"]["added"] == a["nonempty_frames"]-1 and
                    min(3,n) <= a["nonempty_frames"] <= min(259,n), "Bad boundary count")
            tags = a["timestamp_labels"]
            require(min(n,3) <= len(tags) <= 67 and tags == sorted(tags) and
                    all(0 <= t <= a["last_pts"] for t in tags) and
                    group["F"]["added"] == sum(len(str(t))+2 for t in tags), "Bad timestamp labels")
            require(group["G"]["added"] == 0 and len(a["gradient_positions_sha256"]) == 64
                    and 0 <= a["changed_visual"] <= a["visual_tokens"]-min(3,n)*196, "Invalid G layout")
            for k, r in group.items():
                require(r["prediction"] == study.choice(ovo.letters(ref), r["logits"]) and
                        r["inputs"] == a["visual_tokens"] + r["added"] and 0 < r["read_s"] < math.inf,
                        f"Bad arm {k}, question {ref['id']}")
        return row
