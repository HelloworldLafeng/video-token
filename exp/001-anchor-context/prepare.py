"""Prepare only the requested assets. Publish each extracted video atomically."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from data import (ASSETS, MODEL, MODEL_REV, OVO_ANN_REV, OVO_REV, ROOT, SB_CSV, SB_REV,
                  dataset_dir, questions, video_list)

HUB_ENDPOINT = (os.environ.get("HF_ENDPOINT") or (ROOT / "scripts/hf-endpoint").read_text().strip()).rstrip("/")


def copy_video(stream, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".mp4.part")
    with partial.open("wb") as output:
        shutil.copyfileobj(stream, output, length=1024 * 1024)
    if not partial.stat().st_size:
        raise IOError(f"Empty member: {target}")
    os.replace(partial, target)


def download(repo, rev, name, directory):
    return Path(hf_hub_download(repo, name, repo_type="dataset", revision=rev, local_dir=directory,
                                endpoint=HUB_ENDPOINT, token=False))


def prepare(dataset, limit):
    directory = dataset_dir(dataset)
    directory.mkdir(parents=True, exist_ok=True)
    if dataset == "streamingbench":
        download("mjuicem/StreamingBench", SB_REV, SB_CSV, directory)
    else:
        annotation = directory / "ovo_bench_new.json"
        if not annotation.exists():
            url = f"https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/{OVO_ANN_REV}/data/{annotation.name}"
            part = annotation.with_suffix(".part")
            urllib.request.urlretrieve(url, part)
            json.loads(part.read_text())
            os.replace(part, annotation)

    wanted = video_list(questions(dataset), dataset, limit)
    videos = directory / "videos"
    missing = {v for v in wanted if not (videos / v).is_file()}
    if not missing:
        print(f"{dataset}: {len(wanted)} videos ready")
        return
    staging = directory / ".archives"
    if dataset == "streamingbench":
        groups = sorted({(int(v.split("/")[0][7:]) - 1) // 50 for v in missing})
        for group in groups:
            name = f"Real-Time Visual Understanding_{group*50+1}-{group*50+50}.zip"
            archive = download("mjuicem/StreamingBench", SB_REV, name, staging)
            with zipfile.ZipFile(archive) as z:
                # Unpack all 50 once, including when the requested run is a smoke test.
                for i in range(group*50+1, group*50+51):
                    key = f"sample_{i}/video.mp4"
                    if not (videos / key).exists():
                        with z.open(key) as member:
                            copy_video(member, videos / key)
            archive.unlink()
    else:
        parts = [download("JoeLeelyf/OVO-Bench", OVO_REV, "src_videos.tar.parta" + c, staging)
                 for c in "abcde"]
        # Match the annotation path, retaining dataset subdirectories with duplicate basenames.
        with subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE) as pipe:
            with tarfile.open(fileobj=pipe.stdout, mode="r|*") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    path = Path(member.name)
                    match = next((str(Path(*path.parts[i:])) for i in range(len(path.parts))
                                  if str(Path(*path.parts[i:])) in missing), None)
                    if match is not None:
                        with tar.extractfile(member) as src:
                            copy_video(src, videos / match)
            # tar may stop at its end marker before cat finishes the block padding.
            while pipe.stdout.read(1024 * 1024):
                pass
            if pipe.wait():
                raise IOError("Could not read OVO archive parts")
    absent = [v for v in wanted if not (videos / v).is_file()]
    if absent:
        raise FileNotFoundError(f"Missing {len(absent)} videos, first: {absent[0]}")
    if dataset == "ovo-bench" and not limit:
        for part in parts:
            part.unlink()
    print(f"{dataset}: {len(wanted)} videos ready")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["streamingbench", "ovo-bench"])
    p.add_argument("--limit-videos", type=int)
    args = p.parse_args()
    ASSETS.mkdir(exist_ok=True)
    with (ASSETS / ".prepare-001.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f"Hugging Face Hub endpoint: {HUB_ENDPOINT}", flush=True)
        snapshot_download("llava-hf/llava-onevision-qwen2-7b-ov-hf", revision=MODEL_REV,
                          local_dir=MODEL, allow_patterns=["*.json", "*.safetensors", "merges.txt"],
                          endpoint=HUB_ENDPOINT, token=False)
        prepare(args.dataset, args.limit_videos)
