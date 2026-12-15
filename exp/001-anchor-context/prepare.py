"""Prepare only the requested assets. Publish each extracted video atomically."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

from data import (ASSETS, MODEL, MODEL_REV, OVO_ANN_REV, OVO_REV, ROOT, SB_CSV, SB_REV,
                  check_local_assets, dataset_dir, questions, ready, video_list)
from transfers import OVO_PARTS, ovo_part, retry, sha256

HUB_ENDPOINT = (os.environ.get("HF_ENDPOINT") or (ROOT / "scripts/hf-endpoint").read_text().strip()).rstrip("/")
ANNOTATION_SHA256 = "dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97"


def copy_video(stream, target, expected_size):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".mp4.part")
    with partial.open("wb") as output:
        shutil.copyfileobj(stream, output, length=1024 * 1024)
    if not expected_size or partial.stat().st_size != expected_size:
        raise IOError(f"Incomplete archive member: {target}")
    os.replace(partial, target)


def download(repo, rev, name, directory, repo_type="dataset"):
    def fetch():
        return Path(hf_hub_download(repo, name, repo_type=repo_type, revision=rev,
                                    local_dir=directory, endpoint=HUB_ENDPOINT, token=False))

    return retry(name, fetch)


def ovo_annotation(directory):
    """Use the verified server copy first, including the existing Git SSH cache."""
    path = directory / "ovo_bench_new.json"
    if path.is_file() and sha256(path) == ANNOTATION_SHA256:
        return
    cache = ASSETS / "ovo-annotation.git"

    def from_git():
        return subprocess.check_output(
            ["git", "-C", str(cache), "show", f"{OVO_ANN_REV}:data/{path.name}"],
            stderr=subprocess.DEVNULL, timeout=30)

    def from_raw():
        url = f"https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/{OVO_ANN_REV}/data/{path.name}"
        response = requests.get(url, timeout=(15, 30))
        response.raise_for_status()
        return response.content

    content = None
    if (cache / "HEAD").is_file():
        try:
            content = from_git()
        except subprocess.CalledProcessError:
            pass
    if content is None:
        try:
            content = retry(path.name, from_raw, max_retries=2)
        except requests.RequestException:
            print("OVO annotation: GitHub Raw unavailable, trying pinned Git SSH revision", flush=True)
            if not (cache / "HEAD").is_file():
                subprocess.run(["git", "init", "--bare", "-q", str(cache)], check=True)
            subprocess.run(["git", "-C", str(cache), "fetch", "--depth=1", "--no-tags",
                            "git@github.com:JoeLeelyf/OVO-Bench.git", OVO_ANN_REV],
                           check=True, timeout=180, stdin=subprocess.DEVNULL)
            content = from_git()
    if hashlib.sha256(content).hexdigest() != ANNOTATION_SHA256:
        raise IOError(f"OVO annotation does not match {OVO_ANN_REV}")
    part = path.with_suffix(".part")
    part.write_bytes(content)
    os.replace(part, path)


def prepare_model():
    # Pinned filenames let the Hub client reuse revision-matched local files without
    # doing a remote snapshot listing. Fetch the weight names from the pinned index.
    repo = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
    index = download(repo, MODEL_REV, "model.safetensors.index.json", MODEL, "model")
    shards = set(json.loads(index.read_text())["weight_map"].values())
    names = ["added_tokens.json", "chat_template.json", "config.json", "generation_config.json",
             "merges.txt", "preprocessor_config.json", "processor_config.json", "special_tokens_map.json",
             "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json",
             "video_processor/preprocessor_config.json", "vocab.json"]
    for name in names + sorted(shards):
        download(repo, MODEL_REV, name, MODEL, "model")


def prepare(dataset, limit):
    directory = dataset_dir(dataset)
    directory.mkdir(parents=True, exist_ok=True)
    if dataset == "streamingbench":
        download("mjuicem/StreamingBench", SB_REV, SB_CSV, directory)
    else:
        ovo_annotation(directory)

    wanted = video_list(questions(dataset), dataset, limit)
    videos = directory / "videos"
    missing = {v for v in wanted if not ready(videos / v)}
    print(f"{dataset}: {len(wanted)-len(missing)}/{len(wanted)} requested videos already on disk")
    if not missing:
        print(f"{dataset}: {len(wanted)} videos ready")
        return
    staging = directory / ".archives"
    if dataset == "streamingbench":
        groups = sorted({(int(v.split("/")[0][7:]) - 1) // 50 for v in missing})
        for group in groups:
            name = f"Real-Time Visual Understanding_{group*50+1}-{group*50+50}.zip"
            print(f"Preparing {name}", flush=True)
            archive = download("mjuicem/StreamingBench", SB_REV, name, staging)
            with zipfile.ZipFile(archive) as z:
                # Unpack all 50 once, including when the requested run is a smoke test.
                for i in range(group*50+1, group*50+51):
                    key = f"sample_{i}/video.mp4"
                    if not ready(videos / key):
                        with z.open(key) as member:
                            copy_video(member, videos / key, z.getinfo(key).file_size)
            archive.unlink()
            print(f"Ready: videos {group*50+1}-{group*50+50}", flush=True)
    else:
        print(f"OVO-Bench {OVO_REV}: preparing {len(OVO_PARTS)} volumes", flush=True)
        parts = [ovo_part(staging, name, HUB_ENDPOINT) for name in OVO_PARTS]
        print(f"Extracting {len(missing)} missing videos", flush=True)
        # Match the annotation path, retaining dataset subdirectories with duplicate basenames.
        with subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE) as pipe:
            with tarfile.open(fileobj=pipe.stdout, mode="r|*") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    # Both annotations and tar member names use POSIX separators.
                    suffixes = member.name.split("/")
                    match = next((key for i in range(len(suffixes))
                                  if (key := "/".join(suffixes[i:])) in missing), None)
                    if match is not None:
                        with tar.extractfile(member) as src:
                            copy_video(src, videos / match, member.size)
                        missing.remove(match)
                        if len(missing) % 25 == 0:
                            print(f"OVO-Bench: {len(missing)} videos left to extract", flush=True)
            # tar may stop at its end marker before cat finishes the block padding.
            while pipe.stdout.read(1024 * 1024):
                pass
            if pipe.wait():
                raise IOError("Could not read OVO archive parts")
    absent = [v for v in wanted if not ready(videos / v)]
    if absent:
        raise FileNotFoundError(f"Missing {len(absent)} videos, first: {absent[0]}")
    if dataset == "ovo-bench" and not limit:
        for part in parts:
            part.unlink()
    print(f"{dataset}: {len(wanted)} videos ready")


if __name__ == "__main__":
    import fcntl

    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["streamingbench", "ovo-bench"])
    p.add_argument("--limit-videos", type=int)
    args = p.parse_args()
    ASSETS.mkdir(exist_ok=True)
    with (ASSETS / ".prepare-001.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f"Hugging Face Hub endpoint: {HUB_ENDPOINT}", flush=True)
        prepare_model()
        prepare(args.dataset, args.limit_videos)
        check_local_assets(args.dataset, args.limit_videos)
        print(f"Download complete: {args.dataset}", flush=True)
