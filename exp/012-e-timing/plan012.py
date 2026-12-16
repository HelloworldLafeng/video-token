"""Independent Recent-3 E. The older run objects are only used to read their records."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP10 = HERE.parent / "010-temporal-cues"
sys.path.insert(1, str(EXP10))
from design import ARMS, BASE_METHOD, Experiment, REF, ovo, require, save, study

RESULT10 = EXP10 / "results/ovo-rt-bt-full-fps0.5-EFG-b80a4034b8.json"
RESULT11 = HERE.parent / "011-fluxmem/results/ovo-rt-bt-full-fps0.5-fluxmem-ov-918d756b1b.json"
LF_ID = 198


class ERun(ovo.Run):
    def __init__(self, revision, limit=None):
        self.shared = json.loads(RESULT10.read_text(encoding="utf8"))
        self.exp10 = Experiment(self.shared["config"]["code"])
        require(self.shared["config"] == self.exp10.config and self.exp10.config["lf_id"] == LF_ID,
                "010 configuration changed")
        self.exp9 = self.exp10.old
        self.ref9 = self.exp10.reference
        self.flux = json.loads(RESULT11.read_text(encoding="utf8"))
        fields = ("videos", "model_revision", "fps", "annotation_sha256", "dataset_revision",
                  "tasks", "precision", "chunk", "sampling", "answer", "panel_indices")
        require(all(self.flux["config"][k] == self.exp9.config[k] for k in fields), "011 protocol mismatch")
        self.items, self.fps = self.exp9.items, self.exp9.fps
        require(limit is None or 1 <= limit <= len(self.exp9.videos), "Invalid LIMIT_VIDEOS")
        self.videos = self.exp9.videos[:limit]
        self.panel = self.exp9.panel.intersection(range(len(self.videos)))
        self.full = limit is None
        scope = "full" if self.full else f"first-{limit}"
        self.name = f"ovo-rt-bt-{scope}-fps0.5-E-{revision[:10]}"
        self.root = ovo.ASSETS / "runs" / "012" / self.name
        self.target = HERE / "results" / (self.name+".json") if self.full else self.root / "smoke.json"
        self.config = dict(self.exp9.config, experiment="012", code=revision, scope=scope, videos=self.videos,
                           readouts={"E": ARMS["E"]}, common=study.VARIANTS["D"], lf_id=LF_ID,
                           panel_indices=sorted(self.panel), clock="007 replay, 009 split, one E forward",
                           references=[study.BASE_RESULT.name, REF.name, RESULT10.name, RESULT11.name])
        self.identity = ovo.digest(json.dumps(self.config, sort_keys=True).encode())

    def file(self, i):
        return self.path(BASE_METHOD, i)

    def missing(self):
        return [i for i in range(len(self.videos)) if not self.file(i).is_file()]

    def validate(self, method, i, row):
        super().validate(method, i, row)
        require(method == BASE_METHOD and row["arm"] == "E" and row["single_readouts"] == len(row["questions"]),
                "Expected one E readout per question")
        for a, q in zip(row["questions"], self.items[self.videos[i]]):
            n = a["frames"]
            require(a["prediction"] == study.choice(ovo.letters(q), a["logits"])
                    and min(n, 3) <= a["nonempty_frames"] <= min(n, 259)
                    and a["added"] == a["nonempty_frames"]-1
                    and a["inputs"] == a["visual_tokens"] + a["added"] < a["input_tokens"],
                    f"Invalid E readout: {q['id']}")
        read_s = sum(a["response_s"]-a["flush_s"] for a in row["questions"])
        require(row["kv_s"] == row["compression_s"] and 0 <= row["decode_s"] < row["wall_s"]
                and row["decode_s"]+row["write_s"]+read_s <= row["wall_s"]+1e-5,
                "Non-disjoint timing components")
        require(row["peak_reserved_bytes"] >= row["peak_bytes"] and row["gpu_class"] in ("idle", "shared")
                and row["reserved_panel"] == (i in self.panel) and math.isfinite(row["min_free_mib"]),
                "Invalid GPU accounting")
        return row
