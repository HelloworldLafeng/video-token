"""Fixed panel from 012. Only assets used here are the annotation and source videos."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "001-anchor-context"
sys.path.insert(1, str(HERE.parent / "007-ovo-baselines"))
import protocol as ovo
from protocol import require, save

RESULT = HERE.parent / "012-e-timing/results/ovo-rt-bt-full-fps0.5-E-858dd063d2.json"
QUOTAS = {"AutoEvalMetaData": 6, "Ego4D": 6, "youcook2": 2, "YouTube_Games": 1, "star": 1}
CPU = {"default": None, "auto2": 2, "auto4": 4, "auto8": 8}
METHODS = (*CPU, "nvdec")
ROUNDS = 2
FPS = 0.5
CPU_AV = "13.1.0"
GPU_AV = "16.0.1"
RUNS = ovo.ASSETS / "runs" / "013"
DEPS = RUNS / "deps" / f"av-{GPU_AV}-py{sys.version_info.major}{sys.version_info.minor}"


def select(ref):
    videos = ref["config"]["videos"]
    frame_col = ref["video_columns"].index("frames")
    selected = []
    for source, count in QUOTAS.items():
        ids = [i for i, name in enumerate(videos) if name.startswith(source + "/")]
        ids.sort(key=lambda i: (ref["video_rows"][i][frame_col], i))
        require(len(ids) >= count, "Insufficient videos in " + source)
        selected.extend(ids[(2*j+1)*len(ids)//(2*count)] for j in range(count))
    require(len(set(selected)) == sum(QUOTAS.values()), "Repeated video")
    return selected


def prepare(names):
    # Avoid the 001 CLI, which also prepares a model. Reuse the validated download helpers.
    import fcntl
    import subprocess
    import tarfile
    sys.path.insert(1, str(BASE))
    from prepare import HUB_ENDPOINT, OVO_PARTS, copy_video, ovo_annotation, ovo_part, ready
    ovo.DATA.mkdir(parents=True, exist_ok=True)
    with (ovo.ASSETS / ".prepare-001.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ovo_annotation(ovo.DATA)
        root = ovo.DATA / "videos"
        missing = {v for v in names if not ready(root/v)}
        if not missing:
            return
        print(f"Missing {len(missing)} selected videos. Preparing pinned OVO source volumes.", flush=True)
        parts = [ovo_part(ovo.DATA/".archives", name, HUB_ENDPOINT) for name in OVO_PARTS]
        with subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE) as pipe:
            with tarfile.open(fileobj=pipe.stdout, mode="r|*") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    parts_in_path = member.name.split("/")
                    key = next((v for v in missing if parts_in_path[-len(v.split("/")):] == v.split("/")), None)
                    if key is not None:
                        with tar.extractfile(member) as src:
                            copy_video(src, root/key, member.size)
                        missing.remove(key)
            while pipe.stdout.read(1024*1024):
                pass
            require(pipe.wait() == 0 and not missing, f"Missing selected videos: {missing}")


def panel(limit=None, prepare_assets=False):
    ref = json.loads(RESULT.read_text(encoding="utf8"))
    cfg = ref["config"]
    require(cfg["fps"] == FPS and cfg["annotation_sha256"] == ovo.ANNOTATION
            and cfg["dataset_revision"] == ovo.OVO_REV, "012 data revision mismatch")
    indices = select(ref)
    require(limit is None or 1 <= limit <= len(indices), "LIMIT_VIDEOS must be 1..16")
    names = cfg["videos"]
    if prepare_assets:
        prepare([names[i] for i in indices[:limit]])
    items = ovo.roster()
    require(sorted(items) == names, "012 roster mismatch")
    selected = []
    for i in indices[:limit]:
        qs = [dict(id=q["id"], time=q["time"]) for q in items[names[i]]]
        row = dict(zip(ref["video_columns"], ref["video_rows"][i]))
        require(len(qs) == row["questions"], "Question count mismatch")
        selected.append(dict(index=i, video=names[i], questions=qs, frames=row["frames"]))
    return selected


def verify_history(entry, trace):
    """012 tracks counts in Git and the exact per-question PTS digest on the server."""
    require(len(trace["samples"]) == entry["frames"], f"012 frame count mismatch: {entry['video']}")
    path = ovo.ASSETS / "runs" / "012" / RESULT.stem / "ours_recent3" / f"video-{entry['index']:04d}.json"
    if not path.exists():
        return "frame_count_only"
    old = json.loads(path.read_text(encoding="utf8"))
    require(old["video"] == entry["video"] and old["arm"] == "E", "Wrong 012 checkpoint")
    keys = ("id", "time", "frames", "last_pts", "prefix")
    require([{k: q[k] for k in keys} for q in old["questions"]] == trace["questions"],
            f"012 question prefix mismatch: {entry['video']}")
    return "all_question_prefixes"


def order(index, repeat, active):
    k = index % len(active)
    methods = active[k:] + active[:k]
    return methods if repeat == 0 else methods[::-1]
