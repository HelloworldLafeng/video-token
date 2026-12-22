"""Explicit server-only cleanup for the 001 StreamingBench source videos, separate from 023."""
import argparse
from pathlib import Path
import shutil
import sys


def scan(directory, names):
    if not directory.is_dir() or directory.resolve() != directory:
        raise ValueError("Missing or redirected StreamingBench videos directory")
    files = []
    for name in sorted(names):
        path = directory/name
        if path.resolve() != path or path.is_symlink():
            raise ValueError(f"Refusing a redirected path: {path}")
        if not path.exists():
            continue
        if not path.is_file() or path.is_mount() or path.stat().st_dev != directory.stat().st_dev:
            raise ValueError(f"Not a regular local video: {path}")
        files.append(path)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delete-videos", action="store_true")
    args = parser.parse_args()
    root = Path("/workspace/experiment")
    if Path(__file__).resolve().parents[2] != root:
        raise SystemExit("Expected server checkout /workspace/experiment")
    sys.path.insert(0, str(root/"exp/001-anchor-context"))
    from data import questions
    folder = root/"assets/datasets/streamingbench/videos"
    known = {f"sample_{i}/video.mp4" for i in range(1, 501)}
    annotated = set(questions("streamingbench"))
    if not (499 <= len(annotated) <= 500 and annotated <= known):
        raise SystemExit("StreamingBench CSV does not match the 500 expected paths. Nothing removed.")
    paths = scan(folder, known)
    print(folder, len(paths), "videos,", round(sum(p.stat().st_size for p in paths)/2**30, 2), "GiB")
    if not args.delete_videos:
        print("Preview only. Use --delete-videos to remove these MP4 files.")
        return
    for path in paths:
        path.unlink()
    print("Remaining free space", round(shutil.disk_usage(root).free/2**30, 2), "GiB")


if __name__ == "__main__":
    main()
