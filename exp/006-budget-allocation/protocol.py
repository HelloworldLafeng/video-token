"""Run identity, shared 001 inputs, and validation of per-video records."""
import hashlib
import json
import os
from pathlib import Path
import sys

from policies import ANCHORS, BLOCK, BUDGET, CELLS, GROUPS, METHODS, SEEDS, ARMS, SOURCES, WINDOW

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "001-anchor-context"))
from data import (MODEL_REV, ROOT, SB_REV, check_local_assets, dataset_dir,
                  questions, ready, video_list)

DATASET = "streamingbench"
EXCLUDED = "sample_332/video.mp4"
FPS = 2
MAX_WINDOWS = 64


def save(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


class Run:
    def __init__(self, revision, limit=None):
        self.items = questions(DATASET)
        original = video_list(self.items, DATASET, None)
        if (len(original) != 500 or original[331] != EXCLUDED or
                any(len(self.items[v]) != 5 for v in original)):
            raise ValueError("Unexpected StreamingBench roster or annotations")
        valid = [v for v in original if v != EXCLUDED]
        if limit is not None and not 1 <= limit <= len(valid):
            raise ValueError("LIMIT_VIDEOS must be in 1..499")
        self.videos = valid[:limit]
        self.full = limit is None
        scope = "excl332" if self.full else f"first-{limit}"
        self.name = f"{DATASET}-{scope}-{revision[:10]}"
        self.out = ROOT / "assets/runs/006" / self.name
        self.result = HERE / "results" / (self.name + ".json") if self.full else self.out / "smoke.json"
        self.config = dict(
            experiment="006", code=revision, dataset=DATASET, dataset_revision=SB_REV,
            model_revision=MODEL_REV, precision="bf16", decoding="single option token argmax",
            fps=FPS, window=WINDOW, anchors=ANCHORS, budget=BUDGET, grid_cells=CELLS,
            max_windows=MAX_WINDOWS, window_sampling="001:42", methods=list(METHODS), seeds=list(SEEDS),
            arms={m: dict(budget=q, anchors=a) for m, (q, a) in ARMS.items()},
            quotas="raw global ranks 1-32 and 33-64 per frame, or balanced round-robin",
            tie_stream="002", anchor_ties="stable raster order",
            key_score="post-RoPE adjacent key L2 as in 001",
            temporal_score="1-cosine of pooled pre-projector SigLIP at same cell vs previous sample",
            cold_start="time: cosine distance from same frame mean of unit features on first sample",
            supplemental_policy="002 oldest, update each arm with both selected sets",
            partial="preview from last completed window, discard all state changes",
            primary_contrasts=["time_time-uniform_time", "time_time-key_time", "time_time-key_key"],
            coverage_block_frames=BLOCK, bootstrap_replicates=2000, bootstrap_seed=42,
            scope=scope, videos=self.videos,
            exclusions=[dict(video=EXCLUDED, reason="001 reproducible H.264 InvalidDataError",
                             question_ids=[q["id"] for q in self.items[EXCLUDED]])])
        ann = json.dumps(self.items, sort_keys=True).encode()
        self.config["annotation_sha256"] = hashlib.sha256(ann).hexdigest()
        self.identity = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()

    def initialize(self):
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / "config.json"
        if path.exists():
            self.check_config()
        else:
            save(path, self.config)

    def check_config(self):
        if json.loads((self.out / "config.json").read_text()) != self.config:
            raise ValueError("Run configuration changed, refusing to mix results")

    def path(self, video):
        # Keep the dataset sample ID, including the hole at 332.
        return self.out / (video.split("/")[0] + ".json")

    def validate(self, video, record):
        items = self.items[video]
        if (record["run"] != self.identity or record["video"] != video or
                len(record["questions"]) != len(items)):
            raise ValueError(f"Wrong run, video or question count: {video}")
        for q, ref in zip(record["questions"], items):
            labels = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(ref["options"])])
            if (any(q[k] != ref[k] for k in ("id", "answer", "task", "frames", "time")) or
                    ref["answer"] not in labels or set(q["predictions"]) != set(GROUPS) or
                    not set(q["predictions"].values()) <= labels or
                    not 1 <= q["n_windows"] <= MAX_WINDOWS):
                raise ValueError(f"Invalid question/predictions: {video} {ref['id']}")
        diag = record["diagnostics"]
        if (diag["window_calls"] < 1 or not 0 <= diag["complete_windows"] <= diag["window_calls"]
                or set(diag["anchor_seconds"]) != set(METHODS)
                or set(diag["state_bytes"]) != set(METHODS)
                or set(diag["oldest_seconds"]) != set(GROUPS)
                or set(diag["sum_unique_extra_cells"]) != set(GROUPS)
                or set(diag["quota_hist"]) != set(SOURCES)):
            raise ValueError(f"Missing selector measurements: {video}")
        n = diag["complete_windows"]
        for source in SOURCES:
            for part, size in (("anchors", ANCHORS), ("extras", BUDGET-ANCHORS), ("total", BUDGET)):
                hist = diag["quota_hist"][source][part]
                if (len(hist) != BUDGET+1 or sum(hist) != n*WINDOW or
                        sum(i*c for i, c in enumerate(hist)) != n*size):
                    raise ValueError(f"Inconsistent frame budgets: {video} {source}/{part}")
        return record

    def read(self, video):
        return self.validate(video, json.loads(self.path(video).read_text()))


if __name__ == "__main__":
    # Let 001 check the model, CSV and first video, then check only eligible videos.
    # A deleted sample_332 must not cause a 16.9 GB download on its own.
    check_local_assets(DATASET, 1)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    videos = [v for v in video_list(questions(DATASET), DATASET, None) if v != EXCLUDED]
    missing = [v for v in videos[:limit] if not ready(dataset_dir(DATASET)/"videos"/v)]
    if missing:
        raise SystemExit(f"Missing {len(missing)} videos. First: {missing[0]}")
    print(f"StreamingBench: model and {len(videos[:limit])} requested videos ready")
