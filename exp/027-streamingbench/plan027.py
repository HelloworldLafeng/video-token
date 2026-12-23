"""Frozen table-1 configurations on the Real-Time split. No OVO data required."""
import ast
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(1, str(HERE.parent/"026-qwen-single"))
import plan026 as single
import plan024 as pair
import plan014 as ov
from plan014 import fingerprint, ovo, require, save
from data import SB_CSV, SB_REV, seconds

DATA = ovo.dataset_dir("streamingbench")
ANN = "0121417a71e1dcf367222ae97e9512e3e99725d72e60d50760a050816ccd58da"
VIDEOS = 500
QUESTIONS = 2500
SPECIAL = 331  # Zero-based index of sample_332.
BAD_VIDEO = "sample_332/video.mp4"
TASKS = {"Object Perception":369, "Action Perception":352, "Text-Rich Understanding":321,
         "Clips Summarize":317, "Attribute Perception":312, "Spatial Understanding":246,
         "Counting":188, "Event Understanding":159, "Causal Reasoning":128, "Prospective Reasoning":108}
ROWS = {"ov_rekv":"rekv", "ov_hermes":"hermes", "ov_mukv":"mukv", "ov_fluxmem":"fluxmem",
        "ov_vaster":ov.OURS, "qwen_hermes":"hermes", "qwen_fluxmem":"fluxmem",
        "qwen_vaster":single.METHOD}
LABEL = {**ov.LABEL, ov.OURS:"VASTER", single.METHOD:"VASTER"}
BACKBONES = {"ov":"LLaVA-OneVision (Qwen2-7B)", "qwen":"Qwen2.5-VL-7B-Instruct"}


def parse(row):
    # All 10,000 options already have a label. The shared option renderer adds it back once.
    qid = row["question_id"]
    match = re.fullmatch(r"Real-Time Visual Understanding_sample_(\d+)_(\d+)", qid)
    require(match is not None, f"Unknown ID: {qid}")
    video = int(match[1])
    opts = ast.literal_eval(row["options"])
    require(len(opts) == 4 and all(s.strip().startswith(c+".") for c,s in zip("ABCD",opts)),
            f"Unexpected option labels at {qid}")
    q = dict(id=qid, time=seconds(row["time_stamp"]), task=row["task_type"], text=row["question"],
             options=[s.strip()[2:].strip() for s in opts], answer=row["answer"].strip(),
             frames=row["frames_required"])
    require(0 < q["time"] < math.inf and q["text"].strip() and q["answer"] in list("ABCD")
            and all(q["options"]) and 1 <= video <= VIDEOS, f"Bad annotation: {qid}")
    return f"sample_{video}/video.mp4", q


def roster(raw):
    require(ovo.digest(raw) == ANN, "Wrong StreamingBench Real-Time CSV")
    items = {f"sample_{i}/video.mp4":[] for i in range(1, VIDEOS+1)}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        video, q = parse(row)
        items[video].append(q)
    all_q = [q for qs in items.values() for q in qs]
    require(all(len(qs) == 5 for qs in items.values()) and len({q["id"] for q in all_q}) == QUESTIONS
            and Counter(q["task"] for q in all_q) == TASKS, "Incomplete Real-Time split")
    for qs in items.values():
        qs.sort(key=lambda q:q["time"])  # Stable for equal timestamps, original IDs retained.
    return items


def name_for(code, exclude_332=False):
    scope = "excl332-" if exclude_332 else ""
    return "streamingbench-rt-"+scope+"fps0.5-"+code[:10]


def workspace(code, exclude_332=False):
    return ovo.ASSETS/"runs"/"027"/name_for(code,exclude_332)


def configuration(code, videos, panel):
    ov_params = {m:ovo.PARAMS[m] for m in ov.METHODS if m != "fluxmem"}
    ov_params["fluxmem"] = ov.FLUX_CONFIG
    ov_params[ov.OURS] = dict(ov_params[ov.OURS], arm="E", lf_id=198, **ov.study.VARIANTS["D"])
    config = dict(experiment="027", code=code, dataset="mjuicem/StreamingBench", dataset_revision=SB_REV,
                  annotation=SB_CSV, annotation_sha256=ANN, tasks=TASKS, videos=videos, rows=ROWS,
                  order=list(ROWS), panel_indices=sorted(panel), fps=ov.FPS, chunk=ovo.CHUNK, seed=ovo.SEED,
                  answer="first-token A-D logits, one read per original timestamped question",
                  sampling="first PTS at or after tick, PTS <= question, stable time order",
                  precision="fp16", torch="2.4.1", decoder="PyAV 13.1.0 AUTO-8, 332 packet audit",
                  onevision=dict(model=ovo.MODEL.name, revision=ovo.MODEL_REV, transformers="4.46.3",
                                 methods=ov_params, sources={m:s["revision"] for m,s in ovo.UPSTREAM.items()}),
                  fluxmem_revision=ov.upstream.REVISION,
                  qwen=dict(model=pair.LOCK["model"], revision=pair.LOCK["revision"], transformers="4.57.1",
                            lock=fingerprint(pair.LOCK), size=pair.SIZE, hermes_kv=pair.KV, attention="sdpa",
                            hermes_revision=pair.LOCK["hermes"]["revision"], fluxmem=dict(short=8, mid=64),
                            paired=["hermes","fluxmem"], pair_step=pair.TIME_STEP,
                            vaster=dict(mode="single", time_step=single.TIME_STEP, batch=single.MICRO_BATCH,
                                        samples=4, anchors=32, sweep=32, max_windows=64, recent_frames=3)))
    require(config["fps"] == 0.5 and config["chunk"] == 16 and config["seed"] == 42, "Protocol drift")
    return json.loads(json.dumps(config))


class Run(ov.Run):
    """Reuse 014/024/026 validators without their OVO-specific constructors."""
    def __init__(self, code, exclude_332=False):
        self.exclude_332 = exclude_332
        self.name = name_for(code,exclude_332)
        self.root = workspace(code,exclude_332)
        self.target = HERE/"results"/(self.name+".json")
        self.items = roster((DATA/SB_CSV).read_bytes())
        excluded = {}
        if exclude_332:
            removed = self.items.pop(BAD_VIDEO)
            excluded[BAD_VIDEO] = dict(reason="undecodable zero-filled H.264 packets after 246.3461 s",
                                       questions=[{k:q[k] for k in ("id","time","task")} for q in removed])
        self.videos = list(self.items)
        self.indices = range(len(self.videos))
        self.task_counts = dict(Counter(q["task"] for qs in self.items.values() for q in qs))
        self.nquestions = sum(self.task_counts.values())
        require((len(self.videos),self.nquestions)==((499,2495) if exclude_332 else (500,2500)),
                "Unexpected evaluation set")
        self.panel = set(sorted(self.indices, key=lambda i:fingerprint([42,self.videos[i]]))[:128])
        self.config = configuration(code, self.videos, self.panel)
        self.config.update(scope="excl332" if exclude_332 else "full", excluded=excluded,
                           tasks=self.task_counts, source_tasks=TASKS)
        if exclude_332:
            self.config["decoder"] = "PyAV 13.1.0 AUTO-8"
        self.identity = fingerprint(self.config)
        self.verified = {}
        self.expected = {}
        self.prompts = {}

    def source(self, i):
        return DATA/"videos"/self.videos[i]

    def path(self, method, i):
        # Keep the original zero-based file numbering, including the hole for sample_332.
        return super().path(method, i + int(self.exclude_332 and i >= SPECIAL))

    def initialize(self, create=False):
        ovo.Run.initialize(self, create)

    def validate(self, key, i, row):
        method = ROWS[key]
        require(row["row"] == key and row["torch"].split("+")[0] == self.config["torch"]
                and row["gpu"] and row["peak_bytes"] > 0 and math.isfinite(row["wall_s"]),
                f"Wrong row or environment: {key}/{i}")
        require(all(a["prediction"] in list("ABCD") for a in row["questions"]),
                f"Invalid choice: {key}/{i}")
        if key.startswith("ov_"):
            return ov.Run.validate(self, method, i, row)
        if method == single.METHOD:
            # 026 checks text lengths against an independent run of the same Qwen video template.
            if self.items[self.videos[i]][0]["id"] not in self.prompts:
                prior = self.read("qwen_fluxmem",i)
                self.prompts.update({a["id"]:a for a in prior["questions"]})
            return single.SingleRun.validate(self, method, i, row)
        return pair.Study.validate(self, method, i, row)
