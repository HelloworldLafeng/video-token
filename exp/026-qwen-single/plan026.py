"""One standalone streaming method. Reuse the input verification and clocks of 014."""
import copy
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP24 = HERE.parent/"024-qwen-ovo"
EXP25 = HERE.parent/"025-epm-audit"
sys.path.insert(1,str(EXP24))
from plan024 import (CELLS, DECODER, NFRAMES, NQUESTIONS, NVIDEOS, PREFIX, SIDE, SIZE,
                     Study, fingerprint, ovo, require, save, study)
from verify014 import require_full, verify

METHOD = "single_vaster"
TIME_STEP = 4   # one real sample every 2s, 2 temporal ticks per second
WINDOW, KEEP, CAP, MICRO_BATCH = 4, 3, 64, 8
CODE24 = "d444e62a3cefe694ccff3138d65fe4d46652865e"
REF24 = EXP24/"results"/f"ovo-rt-bt-qwen25-fps0.5-{CODE24[:10]}.json"
SHA24 = "c5b666f048cfe034cc623c41f34b2bcb1b04b40e0d2b855b354bd50c020dbb1d"
REF25 = EXP25/"results"/"ovo-epm-qwen-grid-check-1aac1acd93.json"
SHA25 = "f41217f1c869f6c23cb992ba93f8467ef2b941533b4da03054a3973c370fbf21"


def validate_answer(a,q,prior):
    n = a["frames"]
    require(n == prior["frames"] == a["grids"] == a["grids_encoded"] and n>0,
            f"Expected exactly one grid per sample at {q['id']}")
    require(a["text_tokens"] == prior["text_tokens"] and
            a["prediction"] == study.choice(ovo.letters(q),a["logits"]), "Prompt or prediction mismatch")
    base = min(CAP,(n+WINDOW-1)//WINDOW)*64
    dense = min(n,KEEP)*CELLS
    require(a["base_tokens"]==base and a["dense_tokens"]==dense and a["recent_samples"]==min(n,KEEP)
            and 0 <= a["overlap"] <= min(base,dense)
            and dense <= a["visual_tokens"] == base+dense-a["overlap"] <= n*CELLS
            and a["input_tokens"]==a["text_tokens"]+a["visual_tokens"]
            and len(a["layout_sha256"])==64, "Invalid sparse/dense union")
    require(0<=a["flush_s"]<=a["response_s"] and math.isfinite(a["response_s"]), "Bad response time")


class SingleRun(Study):
    def __init__(self,revision):
        super().__init__(CODE24)
        ref = json.loads(REF24.read_bytes())
        require(fingerprint(ref)==SHA24 and ref["config"]==self.config, "Unexpected 024 reference")
        self.prompts = ref["table"]["vaster"]["question_stats"]
        self.name = f"ovo-rt-bt-qwen25-single-{revision[:10]}"
        self.root = ovo.ASSETS/"runs"/"026"/self.name
        self.target = HERE/"results"/(self.name+".json")
        self.config = {k:v for k,v in self.config.items() if k not in
                       ("hermes_revision","fluxmem_revision","fluxmem","hermes_kv","pilot")}
        self.config.update(experiment="026",code=revision,reference_024=SHA24,reference_025=SHA25,
                           methods=[METHOD], temporal_step=TIME_STEP, grids_per_sample=1,
                           image_batch=MICRO_BATCH, encoding="025 independent images, no temporal pairing",
                           vaster=dict(samples=WINDOW,anchors=32,sweep=32,max_windows=CAP,
                                       recent_frames=KEEP,features="pre-merger 2x2 mean",
                                       readout="Qwen M-RoPE on original sample coordinates"))
        self.identity = fingerprint(self.config)

    def initialize(self,create=False):
        # 014 and any rebuilt 024 checks are read-only. Rebuild under 026 if necessary.
        inputs = copy.copy(self.base)
        for name,root in (("014",self.base.root),("024",ovo.ASSETS/"runs"/"024"/REF24.stem/"inputs"),
                          ("026",self.root/"inputs")):
            inputs.root = root
            try:
                checked = require_full(inputs)
                break
            except (OSError,ValueError,KeyError,TypeError,IndexError):
                if name=="026":
                    if not create:
                        raise
                    checked = verify(inputs)
        require(all(checked[k]==self.reference[k] for k in ("digest","videos","frames","questions")),
                "OVO inputs differ from 014")
        self.verified = inputs.verified
        self.verification = dict(checked,source=name)
        ovo.Run.initialize(self,create=create)

    def validate(self,method,i,row):
        require(method==METHOD==row["method"] and row["run"]==self.identity
                and row["video"]==self.videos[i] and row["decoder"]==DECODER, "Wrong 026 checkpoint")
        ref = self.verified[i]
        answers = row["questions"]
        require(row["input_digest"]==ref["digest"] and row["frames"]==self.expected[i]
                and [{k:a[k] for k in PREFIX} for a in answers]==ref["prefixes"], "Prefix drift from 014")
        for j,(a,q) in enumerate(zip(answers,self.items[row["video"]],strict=True),1):
            require(a["forward"]==j and all(a[k]==q[k] for k in ("id","time","answer","task")),
                    "Missing, repeated or altered question")
            validate_answer(a,q,self.prompts[q["id"]])
        read = sum(a["response_s"]-a["flush_s"] for a in answers)
        require(0 <= row["decode_s"] and 0 <= row["kv_s"] == row["compression_s"] <= row["write_s"]+1e-5
                and row["decode_s"]+row["write_s"]+read <= row["wall_s"]+1e-5
                and math.isfinite(row["wall_s"]) and row["gpu_class"] in ("idle","shared")
                and row["reserved_panel"]==(i in self.panel)
                and row["peak_reserved_bytes"] >= row["peak_bytes"] > 0
                and row["torch"].split("+")[0]==self.config["torch"], "Invalid GPU or timing record")
        return row
