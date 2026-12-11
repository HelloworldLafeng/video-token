"""Prepare only the requested assets. Publish each extracted video atomically."""
import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from email.utils import parsedate_to_datetime
from pathlib import Path

from huggingface_hub import hf_hub_download
from requests.exceptions import ChunkedEncodingError, ReadTimeout

from data import (ASSETS, MODEL, MODEL_REV, OVO_ANN_REV, OVO_REV, ROOT, SB_CSV, SB_REV,
                  check_local_assets, dataset_dir, questions, ready, video_list)

HUB_ENDPOINT = (os.environ.get("HF_ENDPOINT") or (ROOT / "scripts/hf-endpoint").read_text().strip()).rstrip("/")


def copy_video(stream, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".mp4.part")
    with partial.open("wb") as output:
        shutil.copyfileobj(stream, output, length=1024 * 1024)
    if not partial.stat().st_size:
        raise IOError(f"Empty member: {target}")
    os.replace(partial, target)


def rate_limit_response(error):
    # Hub 0.27 can wrap the resolver's 429 inside LocalEntryNotFoundError.
    while error is not None:
        response = getattr(error, "response", None)
        if response is not None and response.status_code == 429:
            return response
        error = error.__cause__ or error.__context__
    return None


def cooldown(headers, fallback):
    value = headers.get("Retry-After", "").strip()
    if value.isdigit():
        return max(1, int(value))
    if value:
        try:
            return max(1, int(parsedate_to_datetime(value).timestamp() - time.time()) + 1)
        except (ValueError, TypeError, OverflowError):
            pass
    reset = re.search(r"(?:^|;)\s*t=(\d+)\b", headers.get("RateLimit", ""))
    return int(reset[1]) + 1 if reset else fallback


def download(repo, rev, name, directory, repo_type="dataset"):
    fallback = 300
    transfer_delay = 10
    while True:
        try:
            return Path(hf_hub_download(repo, name, repo_type=repo_type, revision=rev,
                                        local_dir=directory, endpoint=HUB_ENDPOINT, token=False))
        except (ChunkedEncodingError, ReadTimeout) as error:
            # Re-enter the Hub client with the same destination and revision. Its
            # on-disk .incomplete length is the authoritative resume offset.
            seconds = transfer_delay
            transfer_delay = min(300, transfer_delay * 2)
            reason = type(error).__name__
        except Exception as error:
            response = rate_limit_response(error)
            if response is None:
                raise
            seconds = cooldown(response.headers, fallback)
            fallback = min(1800, fallback * 2)
            reason = "HTTP 429"
        print(f"{reason}: waiting {seconds}s before retrying {name}", flush=True)
        time.sleep(seconds)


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
        annotation = directory / "ovo_bench_new.json"
        if not annotation.exists():
            url = f"https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/{OVO_ANN_REV}/data/{annotation.name}"
            part = annotation.with_suffix(".part")
            urllib.request.urlretrieve(url, part)
            json.loads(part.read_text())
            os.replace(part, annotation)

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
                            copy_video(member, videos / key)
            archive.unlink()
            print(f"Ready: videos {group*50+1}-{group*50+50}", flush=True)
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
    absent = [v for v in wanted if not ready(videos / v)]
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
        prepare_model()
        prepare(args.dataset, args.limit_videos)
        check_local_assets(args.dataset, args.limit_videos)
        print(f"Download complete: {args.dataset}", flush=True)
