"""OVO RT+BT. No torch imports here: planning, validation and reports run on CPU."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "001-anchor-context"))
from data import ASSETS, MODEL, MODEL_REV, OVO_ANN_REV, OVO_REV, dataset_dir, questions
sys.path.pop(0)

UPSTREAM = json.loads((HERE / "upstream.json").read_text(encoding="utf8"))
OURS = ("ours", "ours_recent3")
METHODS = (*UPSTREAM, *OURS)
REPORT_GROUPS = (METHODS, tuple(UPSTREAM), OURS)
TASKS = {"RT": ("OCR", "ACR", "ATR", "STU", "FPD", "OJR"), "BT": ("EPM", "ASI", "HLD")}
EXPECTED = dict(OCR=149, ACR=109, ATR=116, STU=178, FPD=101, OJR=184, EPM=297, ASI=148, HLD=186)
ANNOTATION = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"
DATA = dataset_dir("ovo-bench")
CHUNK = 16
SEED = 42
OUR_PARAMS = dict(policy="006/time_time", seed=SEED, window=4, anchors=32, budget=64,
                  cells=196, max_windows=64, window_sampling="001:42")
PARAMS = {
    "rekv": dict(n_local=15000, topk=64, chunk_size=1),
    "hermes": dict(kv_size=4000, streaming=True),
    "mukv": dict(n_local=15000, topk=64, chunk_size=1, granularities=[49, 196, 784],
                 granularity_topks=[20, 32, 12], enable_compression=True, keep_ratio_49=0.1,
                 keep_ratio_196=0.1, keep_ratio_784=0.8, importance_method="attention_fft_weighted",
                 dedup_enabled=False, fft_enabled=True, fft_method="fft", attention_weight_49=0.5,
                 attention_weight_196=0.7, attention_weight_784=0.8, attention_layer_strategy="last",
                 use_unified_layer=False, enable_rerank=True, rerank_alpha=0.3, rerank_beta=0.3,
                 rerank_top_n=5, rerank_reverse=False),
    "ours": dict(OUR_PARAMS, recent_frames=0),
    "ours_recent3": dict(OUR_PARAMS, recent_frames=3),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def sources(method, download=False, base=ASSETS / "upstream"):
    """Only import reviewed files, pinned to a commit and individual byte hashes."""
    spec = UPSTREAM[method]
    root = base / method / spec["revision"]
    for rel, sha in spec["sha256"].items():
        path = root / rel
        if path.is_file() and digest(path.read_bytes()) == sha:
            continue
        require(download, f"Missing/modified {path}. Run prepare first.")
        url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['revision']}/{rel}"
        print("Fetching", url, flush=True)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    content = response.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        require(digest(content) == sha, f"Upstream hash mismatch: {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(content)
        os.replace(tmp, path)
    return root


def roster():
    from collections import Counter
    require(digest((DATA / "ovo_bench_new.json").read_bytes()) == ANNOTATION,
            f"Wrong OVO annotation: expected {OVO_ANN_REV}")
    grouped = questions("ovo-bench")
    rows = [q for qs in grouped.values() for q in qs]
    require(len(grouped) == 512 and len({q["id"] for q in rows}) == 1468
            and Counter(q["task"] for q in rows) == EXPECTED, "Wrong OVO RT+BT roster")
    for q in rows:
        require(0 <= q["time"] < math.inf and q["answer"] in letters(q), f"Invalid {q['id']}")
    return grouped


def letters(q):
    return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(q["options"])]


def prompt(q):
    choices = "\n".join(f"{label}. {opt.strip()}" for label, opt in zip(letters(q), q["options"]))
    return f"{q['text'].strip()}\n{choices}\nAnswer with the option letter only."


class Run:
    def __init__(self, revision, fps, limit):
        self.items = roster()
        require(fps in (0.5, 1, 2), "Use FPS=0.5, 1 or 2")
        require(limit is None or 1 <= limit <= 512, "LIMIT_VIDEOS must be in 1..512")
        self.full = limit is None
        self.videos = sorted(self.items)[:limit]
        self.fps = fps
        scope = "full" if self.full else f"first-{limit}"
        self.name = f"ovo-rt-bt-{scope}-fps{fps:g}-{revision[:10]}"
        self.root = ASSETS / "runs" / "007" / self.name
        self.target = HERE / "results" / (self.name + ".json") if self.full else self.root / "smoke.json"
        self.config = dict(experiment="007", code=revision, fps=fps, scope=scope, videos=self.videos,
                           model=MODEL.name, model_revision=MODEL_REV, dataset_revision=OVO_REV,
                           annotation_revision=OVO_ANN_REV, annotation_sha256=ANNOTATION,
                           tasks=TASKS, methods=PARAMS, chunk=CHUNK, precision="fp16",
                           upstream={m: s["revision"] for m, s in UPSTREAM.items()},
                           sampling="first arrived frame per tick, real PTS <= question",
                           answer="option-letter logits, official gt index", seed=SEED,
                           torch="2.4.1", transformers="4.46.3")
        self.config = json.loads(json.dumps(self.config))
        self.identity = digest(json.dumps(self.config, sort_keys=True).encode())

    def initialize(self, create=False):
        path = self.root / "config.json"
        if create and not path.exists():
            save(path, self.config)
        require(json.loads(path.read_text()) == self.config, "Run config changed. Refusing to mix results.")

    def path(self, method, i):
        return self.root / method / f"video-{i:04d}.json"

    def summary_path(self, methods):
        if methods == METHODS:
            return self.target
        if self.full and methods in REPORT_GROUPS:
            return self.target.with_name(self.target.stem + "-" + "-".join(methods) + ".json")
        return self.root / ("-".join(methods) + ".json")

    def validate(self, method, i, row):
        video = self.videos[i]
        qs = self.items[video]
        require(row["run"] == self.identity and row["video"] == video and row["method"] == method
                and len(row["questions"]) == len(qs), f"Wrong result: {method} {video}")
        prev = 0
        for a, q in zip(row["questions"], qs):
            require(all(a[k] == q[k] for k in ("id", "time", "task", "answer"))
                    and a["prediction"] in list(letters(q)) and 0 <= a["last_pts"] <= q["time"]
                    and 0 < a["frames"] <= row["frames"] and a["frames"] >= prev and len(a["prefix"]) == 64
                    and 0 <= a["flush_s"] <= a["response_s"] < math.inf,
                    f"Invalid prediction or prefix: {method} {video} {q['id']}")
            prev = a["frames"]
            if method in OURS:
                n = a["frames"]
                recent = min(n, PARAMS[method]["recent_frames"])
                windows = math.ceil(n / OUR_PARAMS["window"])
                base = min(windows, OUR_PARAMS["max_windows"]) * OUR_PARAMS["budget"]
                added = a["extra_tokens"]
                require(isinstance(added, int) and a["base_tokens"] == base and a["visual_tokens"] == base + added
                        and 0 <= added <= recent * OUR_PARAMS["cells"]
                        and recent * OUR_PARAMS["cells"] <= a["visual_tokens"] <= n * OUR_PARAMS["cells"]
                        and len(a["base_positions_sha256"]) == 64,
                        f"Invalid Ours token counts: {video} {q['id']}")
        require(prev == row["frames"] and row["gpu"] and row["peak_bytes"] > 0
                and 0 < row["kv_s"] <= row["write_s"] <= row["wall_s"] < math.inf,
                f"Incomplete timings: {video}")
        if method == "rekv":
            require(row["compression_s"] is None, "ReKV has no standalone token compression")
        else:
            require(0 < row["compression_s"] <= row["kv_s"], f"Invalid compression time: {video}")
        return row

    def read(self, method, i):
        return self.validate(method, i, json.loads(self.path(method, i).read_text(encoding="utf8")))
