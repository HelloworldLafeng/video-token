"""017 uses exactly the 016 questions and sampler. Neither arm depends on old server checkpoints."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "016-keydiff-coverage"
sys.path.insert(1, str(PREV))
import plan016
from plan016 import (ANCHORS, BUDGET, CELLS, DATASET, FPS, MAX_WINDOWS, ROOT, SCORING, SEEDS, SIDE,
                     WINDOW, previous, require, save)
from policies import permutation  # 002's frame-keyed random priority

REFERENCE = PREV / "results/streamingbench-excl332-keydiff-464647023a.json"
METHODS = ("keydiff", "temporal")
GROUPS = tuple(f"{method}-{seed}" for seed in SEEDS for method in METHODS)
LABELS = dict(keydiff="KeyDiff Top-32 + Random-32", temporal="Temporal Difference Top-32 + Random-32")
TILE = 336


def example_indices(lengths):
    # Decide which frames to export before observing scores, overlap or predictions.
    ids = sorted((i for i,n in enumerate(lengths) if n >= WINDOW),key=lambda i:(lengths[i],i))
    count = min(len(ids),8)
    return {i: WINDOW*((int(lengths[i])//WINDOW+1)//2)
            for i in (ids[(2*j+1)*len(ids)//(2*count)] for j in range(count))}


class Run(plan016.Run):
    def __init__(self, revision, limit=None):
        self.ref = json.loads(REFERENCE.read_text(encoding="utf8"))
        ref = self.ref["config"]
        super().__init__(ref["code"],limit)
        require(all(value==ref[k] for k,value in self.config.items() if k not in ("videos","scope"))
                and self.videos==ref["videos"][:limit], "016 protocol differs from the current inputs")
        with np.load(REFERENCE.with_name(REFERENCE.stem+"-videos.npz"),allow_pickle=False) as data:
            require(data["videos"].tolist() == ref["videos"],"016 trace order changed")
            self.lengths = dict(zip(self.videos,data["frames"][:limit].tolist(),strict=True))
        self.examples = {self.videos[i]:end for i,end in example_indices(list(self.lengths.values())).items()}
        self.name = f"streamingbench-{self.config['scope']}-kd-td-{revision[:10]}"
        self.out = ROOT/"assets/runs/017"/self.name
        self.result = HERE/"results"/(self.name+".json") if self.full else self.out/"smoke.json"
        for k in ("coverage","coverage_block_frames","history","trace_rows"):
            self.config.pop(k)
        self.config.update(experiment="017",code=revision,reference_protocol=REFERENCE.name,
                           methods=list(METHODS),groups=list(GROUPS),seeds=list(SEEDS),
                           scoring=dict(keydiff=SCORING, temporal="006 time_time: pooled pre-projector SigLIP "
                                        "unit vectors, same-cell cosine change, first frame vs centroid"),
                           quotas="independent full-window top 32 and frame counts of ranks 33-64",
                           random_priority="002 fresh, shared video/seed/frame priority; exclude own anchors",
                           readouts_per_question=len(GROUPS),timing_seed=SEEDS[0],
                           timing="synchronized score (including prefill or visual pooling) + rank + fresh selection",
                           primary_windows="complete 4-frame windows only",order="alternate by video and call",
                           overlap="intersection of (frame,cell) anchors divided by 32",
                           examples=self.examples,tile_px=TILE)
        self.identity = hashlib.sha256(json.dumps(self.config,sort_keys=True).encode()).hexdigest()

    def validate(self, video, record):
        require(record["run"]==self.identity and record["video"]==video and
                record["ordinal"]==self.videos.index(video) and
                record["trace"]==self.trace_path(video).name and len(record["sha256"])==64 and
                record["frames"]==self.lengths[video] and record["forwards"]==len(self.items[video])*len(GROUPS),
                f"Wrong run, sample count or readouts: {video}")
        require(record["example_end"]==self.examples.get(video), "Wrong illustration window")
        for q, ref in zip(record["questions"],self.items[video],strict=True):
            labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(ref["options"])])
            require(all(q[k]==ref[k] for k in ("id","task","time","frames","answer"))
                    and q["answer"] in labels and set(q["predictions"])==set(GROUPS)
                    and set(q["predictions"].values())<=set(labels)
                    and 0 < q["seen"] <= record["frames"] and 0 <= q["last_pts"] <= q["time"]
                    and len(q["window_ends"])==min(MAX_WINDOWS,(q["seen"]+WINDOW-1)//WINDOW)
                    and sorted(set(q["window_ends"]))==q["window_ends"] and q["window_ends"][-1]==q["seen"],
                    f"Wrong question or prediction: {q['id']}")
        require(record["questions"][-1]["seen"]==record["frames"],"Extra frames after last question")
        return record
