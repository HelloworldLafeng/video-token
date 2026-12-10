"""Resume at video boundaries. Workers shard the same immutable video list."""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import torch

from data import MODEL_REV, OVO_ANN_REV, OVO_REV, SB_REV, dataset_dir, questions, video_list
from engine import FPS, MAX_WINDOWS, WINDOW, Memory, Reader, sampled_frames
from selection import ANCHORS, BUDGET, GROUPS, MATCH_RADIUS


def save(path, obj):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def get_config(dataset, videos, revision):
    return dict(dataset=dataset, videos=videos, code=revision,
        model_revision=MODEL_REV, dataset_revision=SB_REV if dataset == "streamingbench" else OVO_REV,
        annotation_revision=SB_REV if dataset == "streamingbench" else OVO_ANN_REV,
        fps=FPS, window=WINDOW, anchors=ANCHORS, budget=BUDGET, max_windows=MAX_WINDOWS,
        match_radius=MATCH_RADIUS, seed=42, groups=list(GROUPS), torch=torch.__version__,
        precision="bf16", decoding="single option token argmax", gpu=torch.cuda.get_device_name())


def evaluate(reader, path, video, items):
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    memory = Memory(video)
    frames, rows = [], []
    window_index = 0
    qi = 0
    partial = None
    costs = {g: 0.0 for g in GROUPS}

    def encode():
        window = reader.encode(frames, video, window_index)
        for g in GROUPS:
            costs[g] += window.costs[g]
        return window

    def answer_until(next_time):
        nonlocal qi, partial
        while qi < len(items) and items[qi]["time"] < next_time:
            q = items[qi]
            if frames and partial is None:
                partial = encode()
            windows = memory.read(partial)
            preds = {g: reader.answer(q, windows, g) for g in GROUPS}
            rows.append(dict(id=q["id"], task=q["task"], frames=q["frames"], time=q["time"],
                             answer=q["answer"], predictions=preds, n_windows=len(windows),
                             visual_tokens=BUDGET*len(windows),
                             supports={g: sum(w.supports[g] for w in windows) for g in GROUPS}))
            qi += 1

    for stamp, frame in sampled_frames(path):
        # Answer before materializing the first frame strictly past this timestamp.
        answer_until(stamp)
        if qi == len(items):
            break
        frames.append(frame.to_image().convert("RGB"))
        partial = None
        if len(frames) == WINDOW:
            memory.append(encode())
            window_index += 1
            frames.clear()
    answer_until(float("inf"))
    torch.cuda.synchronize()
    return dict(video=video, questions=rows, prefix_seconds=items[-1]["time"],
                wall_seconds=time.perf_counter()-start,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(), selector_seconds=costs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["streamingbench", "ovo-bench"])
    p.add_argument("--limit-videos", type=int)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    args = p.parse_args()
    grouped = questions(args.dataset)
    videos = video_list(grouped, args.dataset, args.limit_videos)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = get_config(args.dataset, videos, args.revision)
    with (out / ".config.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = out / "config.json"
        if config.exists() and json.loads(config.read_text()) != cfg:
            raise ValueError(f"Run configuration changed; choose a new output directory: {out}")
        save(config, cfg)
    reader = None
    for i in range(args.shard_index, len(videos), args.shards):
        result = out / f"video-{i:05d}.json"
        with result.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if result.exists():
                continue
            if reader is None:
                reader = Reader()
            video = videos[i]
            print(f"[{i+1}/{len(videos)}] {video}", flush=True)
            record = evaluate(reader, dataset_dir(args.dataset)/"videos"/video, video, grouped[video])
            save(result, record)


if __name__ == "__main__":
    main()
