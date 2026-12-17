"""Five immutable methods and one AUTO-8 protocol. No model imports here."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[1:1] = [str(HERE.parent / name) for name in ("012-e-timing", "011-fluxmem", "013-decode")]
from plan012 import ERun, BASE_METHOD, ovo, require, save, study
from plan011 import CONFIG as FLUX_CONFIG
from plan013 import RESULT, CPU_AV, CPU, FPS
import upstream

OURS = BASE_METHOD  # 007's layout validator expects this key. Only backend012.TimedE executes it.
METHODS = ("rekv", "hermes", "mukv", "fluxmem", OURS)
LABEL = dict(zip(METHODS, ("ReKV", "HERMES", "MuKV", "FluxMem (OneVision port)", "Ours")))
NVIDEOS, NQUESTIONS, NFRAMES = 512, 1468, 71688
DECODER = "auto8"
MIN_FREE = 29*1024  # MiB. Use one admission policy, including 011's long contexts.
PREFIX = ("id", "time", "frames", "last_pts", "prefix")


def fingerprint(obj):
    return ovo.digest(json.dumps(obj, sort_keys=True).encode())


def file_info(path):
    s = path.stat()
    require(s.st_size > 0, f"Empty video: {path}")
    return [s.st_size, s.st_mtime_ns]


class Run(ERun):
    def __init__(self, code):
        self.previous_e = json.loads(RESULT.read_text(encoding="utf8"))
        super().__init__(self.previous_e["config"]["code"])
        require(self.config == self.previous_e["config"], "012 protocol or reference changed")
        require(self.fps == FPS == 0.5 and CPU[DECODER] == 8 and len(self.videos) == NVIDEOS,
                "Unexpected AUTO-8 protocol")
        self.name = f"ovo-rt-bt-full-fps0.5-auto8-{code[:10]}"
        self.root = ovo.ASSETS / "runs" / "014" / self.name
        self.target = HERE / "results" / (self.name+".json")
        params = {m: ovo.PARAMS[m] for m in METHODS if m != "fluxmem"}
        params["fluxmem"] = FLUX_CONFIG
        params[OURS] = dict(params[OURS], arm="E", lf_id=198, **study.VARIANTS["D"])
        self.config = dict(self.config, experiment="014", code=code, methods=params, labels=LABEL,
                           min_free_mib=MIN_FREE, warmup_frames=ovo.CHUNK,
                           order=list(METHODS), decoder=dict(av=CPU_AV, mode="AUTO", threads=8),
                           upstream={**{m: ovo.UPSTREAM[m]["revision"] for m in ovo.UPSTREAM},
                                     "fluxmem": upstream.REVISION},
                           reference_012=RESULT.name, clock="007 replay, synchronized, 009 split",
                           video_passes="two for verification, one fresh pass per measured method")
        self.identity = fingerprint(self.config)
        col = self.previous_e["video_columns"].index("frames")
        self.expected = [row[col] for row in self.previous_e["video_rows"]]
        require(sum(self.expected) == NFRAMES and len(self.expected) == NVIDEOS, "Unexpected 012 counts")
        self.verified = {}

    def source(self, i):
        return ovo.DATA / "videos" / self.videos[i]

    def entry(self, i):
        video = self.videos[i]
        qs = [dict(id=q["id"], time=q["time"]) for q in self.items[video]]
        return dict(index=i, video=video, questions=qs, frames=self.expected[i])

    def check_path(self, i):
        return self.path("verified", i)

    def missing(self, method):
        return [i for i in range(len(self.videos)) if not self.path(method, i).is_file()]

    def validate(self, method, i, row):
        require(method in METHODS and i in self.verified, "Unverified input or unknown method")
        ref = self.verified[i]
        require(row["input_digest"] == ref["digest"] and row["decoder"] == DECODER
                and row["frames"] == self.expected[i], "Mismatched decoder, frame count or input")
        if method == OURS:
            super().validate(method, i, row)
        else:
            ovo.Run.validate(self, method, i, row)
        require([{k:q[k] for k in PREFIX} for q in row["questions"]] == ref["prefixes"],
                f"{method}: PTS mismatch for video {i}")
        read_s = sum(a["response_s"] - a["flush_s"] for a in row["questions"])
        require(0 <= row["decode_s"] and row["decode_s"] + row["write_s"] + read_s <= row["wall_s"] + 1e-5
                and row["gpu_class"] in ("idle", "shared") and math.isfinite(row["min_free_mib"])
                and row["reserved_panel"] == (i in self.panel) and row["peak_reserved_bytes"] >= row["peak_bytes"],
                "Invalid timing or GPU statistics")
        if method == "fluxmem":
            require(row["single_readouts"] == len(row["questions"]) and row["kv_s"] == row["compression_s"],
                    "Expected one FluxMem answer per question")
            for a, q in zip(row["questions"], self.items[self.videos[i]]):
                n = a["frames"]
                short, mid, long = (a[k] for k in ("short_tokens", "mid_tokens", "long_tokens"))
                require(a["prediction"] == study.choice(ovo.letters(q), a["logits"])
                        and short == min(n, 8)*196 and 0 <= mid <= min(max(n-8, 0), 64)*196
                        and 0 <= long <= max(n-72, 0)*196 and short+mid+long == a["visual_tokens"]
                        and a["visual_tokens"] < a["input_tokens"], f"Invalid FluxMem answer {q['id']}")
        return row
