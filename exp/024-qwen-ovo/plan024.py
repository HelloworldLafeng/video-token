"""Locked Qwen2.5-VL protocol on exactly the 014 OVO timeline."""
import copy
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[1:1] = [str(HERE.parent/"014-auto8"), str(ROOT/"scripts/mlvu")]
from plan014 import (DECODER, NFRAMES, NQUESTIONS, NVIDEOS, PREFIX, Run, fingerprint, ovo,
                     require, save, study, upstream)
from verify014 import require_full, verify

LOCK = json.loads((HERE/"sources.json").read_text(encoding="utf8"))
MODEL = ovo.ASSETS/"models"/LOCK["model"].split("/")[-1]
METHODS = ("fluxmem", "hermes", "vaster")
LABEL = dict(fluxmem="FluxMem", hermes="HERMES", vaster="VASTER")
CODE14 = "2d0b7bb01094a79279fc5b875a39f9d2988a0284"
REF14 = "5e726752fffb2f8382b9e0481064f656d2a917e64b0e99309fb5e1583afc7739"
PILOT = (402, 140, 135, 163, 157, 348, 85, 0, 366)
SIDE, CELLS, SIZE, TIME_STEP = 14, 196, 392, 8
KV = 4000
# Two sampled frames per grid, two seconds per sample, two M-RoPE ticks per second.
def grids(n):
    return (n+1)//2


def tail_start(n):
    return max(0, n-3)//2


def encoded_grids(prefixes):
    # Every complete pair is encoded once. An odd prefix adds one temporary grid.
    return prefixes[-1]["frames"]//2 + len({q["frames"] for q in prefixes if q["frames"]%2})


def validate_answer(method, a, q):
    n = a["frames"]
    require(n > 0 and a["grids"] == grids(n) and a["odd_preview"] == bool(n%2), "Invalid temporal grid")
    require(a["prediction"] == study.choice(ovo.letters(q), a["logits"]), "Invalid option scores")
    require(0 <= a["flush_s"] <= a["response_s"] and math.isfinite(a["response_s"]), "Invalid latency")
    count = a["visual_tokens"]
    require(0 < count <= grids(n)*CELLS and a["input_tokens"] == a["text_tokens"]+count,
            "Wrong number of visual or language tokens")
    if method == "vaster":
        dense = (grids(n)-tail_start(n))*CELLS
        base = 64*min(64, (n+3)//4)
        require(a["base_tokens"] == base and a["dense_tokens"] == dense
                and a["recent_samples"] == n-2*tail_start(n)
                and 0 <= a["overlap"] <= min(base, dense)
                and count == base + dense - a["overlap"] and len(a["layout_sha256"]) == 64,
                "VASTER union or budget mismatch")
    elif method == "fluxmem":
        require(min(grids(n),4)*CELLS <= count and a["memory_read_s"] >= 0
                and a["memory_read_s"] <= a["response_s"]-a["flush_s"]+1e-5
                and len(a["layout_sha256"]) == 64, "FluxMem lost a recent pair or invalid timer")
    else:
        require(method == "hermes" and a["kv_max"] <= KV+1
                and 0 < a["kv_min"] <= count <= a["kv_max"], "Invalid HERMES per-layer occupancy")


class Study(Run):
    def __init__(self, code, pilot=False):
        self.base = Run(CODE14)
        ref = json.loads(self.base.target.read_text(encoding="utf8"))
        require(fingerprint(ref) == REF14 and ref["config"] == self.base.config, "014 reference changed")
        self.reference = ref["verification"]
        self.videos, self.items = self.base.videos, self.base.items
        self.panel, self.expected = self.base.panel, self.base.expected
        self.pilot = pilot
        self.indices = list(PILOT) if pilot else list(range(NVIDEOS))
        self.name = f"ovo-rt-bt-qwen25-fps0.5-{code[:10]}"
        self.root = ovo.ASSETS/"runs"/"024"/self.name
        if pilot:
            self.root = self.root/"pilot"
        self.target = self.root/"pilot.json" if pilot else HERE/"results"/(self.name+".json")
        self.config = dict(experiment="024", code=code, pilot=pilot, reference_014=REF14,
                           reference_code=CODE14, input_digest=self.reference["digest"],
                           model=LOCK["model"], model_revision=LOCK["revision"], lock=fingerprint(LOCK),
                           hermes_revision=LOCK["hermes"]["revision"], fluxmem_revision=upstream.REVISION,
                           transformers="4.57.1", torch="2.4.1", attention="sdpa", grid=[SIDE,SIDE],
                           resize=[SIZE,SIZE], temporal_patch_size=2, temporal_step=TIME_STEP,
                           methods=list(METHODS), hermes_kv=KV, fluxmem=dict(short=8, mid=64, stage="prefill"),
                           vaster=dict(samples=4, anchors=32, sweep=32, recent_min_samples=3, max_windows=64,
                                       features="pre-merger 2x2 mean", readout="Qwen native M-RoPE"),
                           indices=self.indices, prompt="Qwen chat, one video, option letter only",
                           **{k:self.base.config[k] for k in ("videos","fps","decoder","seed","precision",
                               "chunk","panel_indices","dataset_revision","annotation_revision","annotation_sha256")})
        self.identity = fingerprint(self.config)
        self.verified = {}

    def initialize(self, create=False):
        source = copy.copy(self.base)
        try:
            checked = require_full(source)
            origin = "014"
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            source.root = self.root.parent/"inputs" if self.pilot else self.root/"inputs"
            if create:
                verify(source)
            checked = require_full(source)
            origin = "024"
        require(all(checked[k] == self.reference[k] for k in ("digest","videos","frames","questions")),
                "Unexpected OVO prefixes, cannot compare with 014")
        self.verified = source.verified
        self.verification = dict(checked, source=origin)
        super().initialize(create=create)

    def missing(self, method):
        return [i for i in self.indices if not self.path(method,i).is_file()]

    def validate(self, method, i, row):
        require(method in METHODS and i in self.indices and row["method"] == method and
                row["run"] == self.identity and row["video"] == self.videos[i], "Wrong checkpoint")
        ref = self.verified[i]
        qs = row["questions"]
        require(row["input_digest"] == ref["digest"] and row["decoder"] == DECODER
                and row["frames"] == self.expected[i] and
                [{k:a[k] for k in PREFIX} for a in qs] == ref["prefixes"], "014 prefix mismatch")
        for j,(a,q) in enumerate(zip(qs,self.items[row["video"]],strict=True)):
            require(all(q[k] == a[k] for k in ("id","task","time","answer")) and a["forward"] == j+1,
                    "Wrong or repeated question")
            validate_answer(method,a,q)
        require(qs[-1]["grids_encoded"] == encoded_grids(qs), "Repeated or missing pair encodings")
        read = sum(a["response_s"]-a["flush_s"] for a in qs)
        require(0 <= row["decode_s"] and 0 <= row["compression_s"] <= row["kv_s"]+1e-5
                and row["kv_s"] <= row["write_s"]+1e-5
                and row["decode_s"] + row["write_s"] + read <= row["wall_s"]+1e-5
                and row["gpu_class"] in ("shared","idle") and row["reserved_panel"] == (i in self.panel)
                and row["peak_reserved_bytes"] >= row["peak_bytes"] > 0
                and row["torch"].split("+")[0] == self.config["torch"], "Invalid timing or environment")
        return row

    def read(self, method, i):
        row = json.loads(self.path(method,i).read_text(encoding="utf8"))
        return self.validate(method,i,row)
