"""009: reproduce exactly the 008 D arm and isolate its measurements."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP8 = HERE.parent / "008-readout-ablation"
# Keep this experiment's run.py ahead of 008's same-named entry point.
sys.path.insert(1, str(EXP8))
import study
from study import BASE_METHOD, ovo, require, save

CODE8 = "e50072b56f11dd7be72a75f3df80f85fa1f1985e"
RESULT8 = EXP8 / "results" / "ovo-rt-bt-full-fps0.5-BCD-e50072b56f.json"
MIN_FREE_MIB = 21 * 1024
MAX_UTIL = 25
IDLE_USED_MIB = 1024
IDLE_UTIL = 10
FLOOR_MIB = 2048
GIB = 1024**3


def panel(videos, items):
    """A systematic quarter in each split, independent of GPU assignment and speed."""
    selected = []
    for tasks in ovo.TASKS.values():
        ids = [i for i, v in enumerate(videos) if items[v][0]["task"] in tasks]
        ids.sort(key=lambda i: (items[videos[i]][-1]["time"], i))
        selected.extend(ids[1::4])
    return sorted(selected)


class TimingRun(ovo.Run):
    def __init__(self, code, limit=None):
        self.previous = study.Study(CODE8)
        self.results8 = json.loads(RESULT8.read_text(encoding="utf8"))
        require(self.previous.config == self.results8["config"], "008 configuration changed")
        require(study.VARIANTS["D"] == dict(system="You are a helpful assistant.", image_newline=False),
                "D must include the system message and omit image_newline")
        self.items, self.fps = self.previous.items, self.previous.fps
        require(limit is None or 1 <= limit <= len(self.previous.videos), "Invalid LIMIT_VIDEOS")
        self.videos = self.previous.videos[:limit]
        self.full = limit is None
        self.panel = set(panel(self.videos, self.items))
        if self.full:
            require(len(self.panel) == 128, "Unexpected timing subset")
        scope = "full" if self.full else f"first-{limit}"
        self.name = f"ovo-rt-bt-{scope}-fps0.5-D-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "009" / self.name
        self.target = HERE / "results" / (self.name+".json") if self.full else self.root / "smoke.json"
        self.config = dict(self.previous.config, experiment="009", code=code, videos=self.videos, scope=scope,
                           readouts={"D": study.VARIANTS["D"]}, reference_008=RESULT8.name,
                           reference_008_code=CODE8, panel_indices=sorted(self.panel),
                           min_free_mib=MIN_FREE_MIB, max_gpu_util_pct=MAX_UTIL, floor_mib=FLOOR_MIB,
                           idle_used_mib=IDLE_USED_MIB, idle_util_pct=IDLE_UTIL,
                           clock="007 replay, CUDA sync, one D forward per question", batch_size=1)
        self.identity = ovo.digest(json.dumps(self.config, sort_keys=True).encode())

    def file(self, i):
        return self.path(BASE_METHOD, i)

    def validate(self, method, i, row):
        super().validate(method, i, row)
        require(method == BASE_METHOD and row["arm"] == "D" and row["single_readouts"] == len(row["questions"]),
                "Expected exactly one D readout per question")
        for a, q in zip(row["questions"], self.items[self.videos[i]]):
            require(a["prediction"] == study.choice(ovo.letters(q), a["logits"]),
                    f"D logit mismatch for {q['id']}")
        read_s = sum(a["response_s"]-a["flush_s"] for a in row["questions"])
        require(row["kv_s"] == row["compression_s"] and 0 <= row["decode_s"] < row["wall_s"]
                and row["decode_s"] + row["write_s"] + read_s <= row["wall_s"] + 1e-5,
                "Non-disjoint timing components")
        require(row["peak_reserved_bytes"] >= row["peak_bytes"] and row["gpu_class"] in ("idle", "shared")
                and row["reserved_panel"] == (i in self.panel) and math.isfinite(row["min_free_mib"]),
                "Invalid GPU accounting")
        return row

    def missing(self):
        return [i for i in range(len(self.videos)) if not self.file(i).is_file()]
