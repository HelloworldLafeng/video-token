"""MLVU-Dev MC. The seven original annotations define the roster before either video batch."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[1:1] = [str(ROOT/"scripts/mlvu"), str(HERE.parent/"014-auto8")]
import download as dl
from plan014 import OURS, ovo, require, save

DATA = Path(os.environ.get("MLVU_ROOT") or ROOT/"assets/datasets/mlvu").resolve()
BATCHES = {"a": ("2_needle", "4_count", "5_order"),
           "b": ("1_plotQA", "3_ego", "6_anomaly_reco", "7_topic_reasoning")}
TASKS = sorted(BATCHES["a"] + BATCHES["b"])
TASK_COUNTS = dict(zip(TASKS, (539, 355, 352, 206, 259, 200, 263), strict=True))
ARMS = ("full", "recent3", "sparse")
LETTERS = "ABCDE"


def config(revision):
    return dict(experiment="023", code=revision, repo=dl.REPO, revision=dl.REV,
                manifest=dl.MANIFEST_SHA256, model=ovo.MODEL.name, model_revision=ovo.MODEL_REV,
                precision="fp16", fps=0.5, chunk=16, decoder="auto8", seed=42,
                sparse=ovo.OUR_PARAMS, video_key="MLVU/sha256", readout="012 E, LF 198, last logits",
                arms=list(ARMS), tasks=TASKS, query="end of full video", metric="task macro accuracy")


def fingerprint(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def parse(task, index, item, videos):
    qid = f"{task}/{index:05d}"
    require(isinstance(item, dict), f"{qid}: expected an annotation object")
    choices = item.get("candidates")
    require(isinstance(choices, list) and 2 <= len(choices) <= len(LETTERS), f"{qid}: invalid options")
    require(isinstance(item.get("question"), str) and item["question"].strip(),
            f"{qid}: empty or missing question")
    require(item.get("answer") is not None, f"{qid}: missing answer field")
    require(isinstance(item.get("video"), str) and item["video"].strip(), f"{qid}: missing video field")
    require(all(x is not None for x in choices), f"{qid}: null candidate")
    opts = [str(x).strip() for x in choices]
    text = item["question"].strip()
    # choice_bench.py formats every original choice, including blank strings.
    # Keep its letter and score it like the others. Never relabel later choices.
    blank_options = [LETTERS[i] for i, opt in enumerate(opts) if not opt]
    require(len(blank_options) < len(opts), f"{qid}: all candidates are blank")
    # Match the official choice_bench.py rule, including its last matching option on ties.
    matches = [i for i, x in enumerate(choices) if x == item["answer"]]
    normalized = [i for i, x in enumerate(opts) if x == str(item["answer"]).strip()]
    if not matches:
        matches = normalized
    require(matches, f"{qid}: answer not found in original options")
    path = f"MLVU/video/{task}/" + Path(item["video"]).name
    require(path in videos, f"{qid}: video missing from locked file list: {path}")
    return dict(id=qid, task=task, text=text, options=opts, answer=LETTERS[matches[-1]],
                blank_options=blank_options, duplicate_answer=len(normalized)>1,
                source=fingerprint(item), path=path, key=videos[path][1])


def roster(rows, root=DATA):
    files = {name:(size, key) for name, size, key in rows}
    batches = {}
    errors = []
    for batch, tasks in BATCHES.items():
        groups = {}
        for task in tasks:
            name = f"MLVU/json/{task}.json"
            size, key = files[name]
            dl.check_file(root/name, key, size)
            items = json.loads((root/name).read_text(encoding="utf-8-sig"))
            require(isinstance(items, list) and items, f"Expected a nonempty list in {task}")
            for i, item in enumerate(items):
                try:
                    q = parse(task, i, item, files)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
                groups.setdefault(q["key"], []).append(q)
        batches[batch] = groups
    if errors:
        raise ValueError(f"023 无法解析 {len(errors)} 条标注，未启动评测。前 20 条错误\n"
                         + "\n".join(errors[:20]))
    require(not (batches["a"].keys() & batches["b"].keys()), "Unexpected overlap between batches")
    return batches


def group_info(groups):
    return {k: [(q["id"], q["source"]) for q in qs] for k, qs in groups.items()}


def locations(points, frames):
    cutoff = max(0, frames-3)*196
    tail = list(range(cutoff, frames*196))
    return {"full": [x for x in points if x < cutoff] + tail, "recent3": tail, "sparse": points}


def expected_windows(key, frames):
    # 001 keeps the latest window plus the 63 lowest-priority hashes among earlier ones.
    last = (frames-1)//4
    def priority(i):
        return hashlib.sha256(f"001:42:MLVU/{key}:{i}".encode()).digest()[:8]
    return set(sorted(range(last), key=priority)[:63] + [last])


def validate(row, key, points, identity, qs=None):
    require(row["run"] == identity and row["key"] == key, "Mixed run or video")
    n = row["frames"]
    require(n > 0 and math.isfinite(row["last_pts"]) and row["last_pts"] >= 0
            and len(row["trace"]) == 64, f"Bad sample trace: {key}")
    require(points == sorted(set(points)) and points and 0 <= points[0] <= points[-1] < 196*n
            and fingerprint(points) == row["positions_sha256"], f"Invalid sparse positions: {key}")
    require(Counter(x//784 for x in points) == {i:64 for i in expected_windows(key, n)},
            f"Wrong sparse windows or budget: {key}")
    views = locations(points, n)
    require(row["layout"] == layout_stats(views), f"Bad input counts: {key}")
    answers = row["questions"]
    require(answers and (qs is None or len(answers) == len(qs)), f"Missing questions: {key}")
    for i, a in enumerate(answers):
        require(set(a["reads"]) == set(ARMS) and a["text_tokens"] > 0, "Missing readout")
        count = a["options"]
        require(2 <= count <= len(LETTERS), "Bad option count")
        if qs is not None:
            q = qs[i]
            require((a["id"], a["source"], count) == (q["id"], q["source"], len(q["options"])),
                    f"Annotation changed: {a['id']}")
            require(all(a[field] == q[field] for field in ("blank_options", "duplicate_answer")),
                    f"Annotation flags changed: {a['id']}")
        truth = None
        for arm in ARMS:
            read = a["reads"][arm]
            logits = read["logits"]
            require(len(logits) == count and all(math.isfinite(x) for x in logits)
                    and read["prediction"] == LETTERS[int(np.argmax(logits))]
                    and type(read["correct"]) is bool, f"Invalid scores: {a['id']}/{arm}")
            if qs is not None:
                require(read["correct"] == (read["prediction"] == q["answer"]), "Bad grading")
            if read["correct"]:
                require(truth in (None, read["prediction"]), "Conflicting correct options")
                truth = read["prediction"]
            shape = row["layout"][arm]
            require(read["input_tokens"] == a["text_tokens"] + shape["tokens"] + shape["frames"] - 1,
                    "Input length or separator mismatch")
        if truth:
            require(all(s["correct"] == (s["prediction"] == truth) for s in a["reads"].values()),
                    "Inconsistent grading")


def layout_stats(views):
    return {arm: dict(tokens=len(pos), frames=len({x//196 for x in pos})) for arm, pos in views.items()}


class Run:
    def __init__(self, revision, batch):
        self.cfg = config(revision)
        self.batch = batch
        self.name = f"mlvu-dev-{revision[:10]}"
        self.root = ROOT/"assets/runs/023"/self.name/batch
        self.prefix = HERE/"results"/f"{self.name}-{batch}"
        self.identity = fingerprint([self.cfg, batch])

    def checkpoint(self, key):
        return self.root/"videos"/(key+".json")

    def load(self, key, questions):
        row = json.loads(self.checkpoint(key).read_text(encoding="utf8"))
        points = row.pop("positions")
        validate(row, key, points, self.identity, questions)
        return row, points
