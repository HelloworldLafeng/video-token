"""Audit native-pair VASTER on the complete timelines of all EPM source videos."""
from pathlib import Path
import json
import sys
import math

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP24 = HERE.parent / "024-qwen-ovo"
sys.path.insert(1, str(EXP24))
from plan024 import Study, PREFIX, fingerprint, ovo, require, save, study

CODE = "d444e62a3cefe694ccff3138d65fe4d46652865e"
REFERENCE = EXP24 / "results" / "ovo-rt-bt-qwen25-fps0.5-d444e62a3c.json"
REPORT_HASH = "c5b666f048cfe034cc623c41f34b2bcb1b04b40e0d2b855b354bd50c020dbb1d"
ARMS = ("pair_vaster", "pair_dense", "single_vaster", "single_dense")
CHECKS = ("pair_pixels", "feature_order", "vector_gather", "mrope", "selector")
METHOD = "audit"


def expected_size(n, width):
    # width is the number of real samples represented by one grid.
    return ((n+width-1)//width)*196


def check_question(row, question, original):
    n = row["frames"]
    require(n == original["frames"] and row["task"] == original["task"]
            and row["text_tokens"] == original["text_tokens"], "Different 024 input")
    require(set(row["arms"]) == set(ARMS) and set(row["checks"]) == set(CHECKS)
            and all(type(x) is bool for x in row["checks"].values()), "Incomplete audit")
    for arm,a in row["arms"].items():
        require(a["prediction"] == study.choice(ovo.letters(question), a["logits"]), "Option score mismatch")
        width = 2 if arm.startswith("pair") else 1
        total = expected_size(n,width)
        if arm.endswith("dense"):
            require(a["visual"] == total, "Missing dense positions")
        else:
            tail = total - max(n-3,0)//width*196
            require(tail <= a["visual"] <= min(total,tail+64*min(64,(n+3)//4))
                    and len(a["layout"]) == 64, "Malformed sparse read")
    require(row["prediction"] == row["arms"]["pair_vaster"]["prediction"]
            and row["selector_symmetric_difference"] >= 0
            and row["checks"]["selector"] == (row["selector_symmetric_difference"]==0),
            "Inconsistent selector comparison")
    require(math.isfinite(row["vector_max_error"]) and row["vector_max_error"]>=0,
            "Nonfinite vector comparison")


class Audit(Study):
    def __init__(self, revision):
        super().__init__(CODE)
        ref = json.loads(REFERENCE.read_bytes())
        require(fingerprint(ref) == REPORT_HASH and self.config == ref["config"], "024 reference changed")
        self.original = ref["table"]["vaster"]
        self.indices = [i for i,v in enumerate(self.videos) if any(q["task"]=="EPM" for q in self.items[v])]
        questions = [q for i in self.indices for q in self.items[self.videos[i]]]
        require((len(self.indices),sum(self.expected[i] for i in self.indices),len(questions),
                 sum(q["task"]=="EPM" for q in questions)) == (70,10300,389,297), "Unexpected EPM roster")
        self.name = f"ovo-epm-qwen-grid-check-{revision[:10]}"
        self.root = ovo.ASSETS/"runs"/"025"/self.name
        self.target = HERE/"results"/(self.name+".json")
        self.config = dict(experiment="025",code=revision,reference=REPORT_HASH,reference_code=CODE,
                           model=self.config["model"],model_revision=self.config["model_revision"],
                           input_digest=self.config["input_digest"],fps=0.5,seed=42,indices=self.indices,
                           arms=list(ARMS),checks=list(CHECKS),scope="full EPM video timelines",
                           pair_grid_step=8,single_grid_step=4,window_samples=4,anchors=32,sweep=32,
                           recent_min_frames=3,grid_side=14,max_windows=64,precision="fp16",
                           readout="Qwen native M-RoPE",dense_chunk=2048)
        self.identity = fingerprint(self.config)

    def validate(self, method, i, row):
        require(i in self.indices and method==row["method"]==METHOD and row["run"] == self.identity
                and row["video"] == self.videos[i], "Unpaired audit")
        ref=self.verified[i]
        answers = row["questions"]
        require(row["input_digest"] == ref["digest"] and row["frames"] == self.expected[i]
                and [{k:a[k] for k in PREFIX} for a in answers] == ref["prefixes"], "Changed visible prefixes")
        for q,a in zip(self.items[row["video"]],answers,strict=True):
            require(all(q[k]==a[k] for k in ("id","task","time","answer")), "Wrong OVO labels")
            check_question(a,q,self.original["question_stats"][a["id"]])
        return row
