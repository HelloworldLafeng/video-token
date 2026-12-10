"""Pinned sources, canonical paths and multiple-choice annotations."""
import ast
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
MODEL = ASSETS / "models/llava-onevision-qwen2-7b-ov-hf"
MODEL_REV = "0d50680527681998e456c7b78950205bedd8a068"
SB_REV = "48872fa707124474ce4c5172ddc58efb8bc88058"
OVO_REV = "fec29e3385747b5642d995370143ba92d2819bd2"
OVO_ANN_REV = "c34093f9a072d93f9e1c6b923446dfba71f4528e"
SB_CSV = "StreamingBench/Real_Time_Visual_Understanding.csv"
OVO_TASKS = {"EPM", "ASI", "HLD", "STU", "OJR", "ATR", "ACR", "OCR", "FPD", "FTP"}


def dataset_dir(dataset):
    return ASSETS / "datasets" / dataset


def seconds(stamp):
    result = 0.0
    for part in stamp.strip().split(":"):
        result = result * 60 + float(part)
    return result


def questions(dataset):
    directory = dataset_dir(dataset)
    grouped = defaultdict(list)
    if dataset == "streamingbench":
        with (directory / SB_CSV).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                qid = row["question_id"]
                video_id = int(re.search(r"sample_(\d+)_", qid).group(1))
                video = f"sample_{video_id}/video.mp4"
                q = dict(id=qid, time=seconds(row["time_stamp"]), task=row["task_type"],
                         text=row["question"], options=ast.literal_eval(row["options"]),
                         answer=row["answer"].strip().upper(), frames=row["frames_required"])
                grouped[video].append(q)
    else:
        for row in json.loads((directory / "ovo_bench_new.json").read_text()):
            if row["task"] not in OVO_TASKS:
                continue
            q = dict(id=str(row["id"]), time=float(row["realtime"]), task=row["task"],
                     text=row["question"], options=row["options"],
                     answer=chr(65 + int(row["gt"])), frames="unspecified")
            grouped[row["video"]].append(q)
    for items in grouped.values():
        items.sort(key=lambda q: (q["time"], q["id"]))
    if not grouped:
        raise ValueError(f"No questions found in {directory}")
    return grouped


def video_list(grouped, dataset, limit):
    if dataset == "streamingbench":
        ordered = sorted(grouped, key=lambda s: int(s.split("/")[0].split("_")[1]))
    else:
        ordered = sorted(grouped)
    return ordered[:limit] if limit else ordered
