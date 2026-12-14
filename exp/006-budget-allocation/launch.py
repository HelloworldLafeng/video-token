"""Local GPU admission and recovery for the 006 container. No remote calls."""
import argparse
import csv
import os
import subprocess
import sys
import time

from protocol import HERE, Run


def devices(value):
    ids = value.split(",") if value else []
    if any(not g.isdecimal() or str(int(g)) != g for g in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Expected distinct numeric GPU indices: {value}")
    return ids


def inventory():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu,name",
        "--format=csv,noheader,nounits"], text=True, timeout=10)
    found = {}
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        i, uuid, free, utilization, name = (s.strip() for s in row)
        if free.isdigit():
            found[i] = (uuid, int(free), int(utilization) if utilization.isdigit() else None, name)
    return found


def visible(i, uuid):
    # Narrow any inherited device allowlist, never widen it.
    for var in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        value = os.getenv(var)
        if value is None or value == "all":
            continue
        ids = value.replace(" ", "").split(",")
        if i not in ids and not any(u.startswith("GPU-") and uuid.startswith(u) for u in ids):
            return False
    return True


def plan(main, extra, snapshots, copies):
    """Require two low-utilization snapshots on already occupied GPUs."""
    jobs = []
    for i in main + extra:
        if not all(i in snapshot for snapshot in snapshots):
            print(f"GPU {i}: unavailable, skipping")
            continue
        uuid, _, _, name = snapshots[-1][i]
        if not visible(i, uuid) or "A100" not in name:
            print(f"GPU {i}: hidden or not A100, skipping")
            continue
        free = min(s[i][1] for s in snapshots)
        loads = [s[i][2] for s in snapshots]
        print(f"GPU {i}: free >= {free} MiB, utilization {loads}")
        if free < 21504:
            continue
        if i in extra and any(v is None or v > 25 for v in loads):
            continue
        jobs.append((i, uuid, "main" if i in main else "helper"))
    if copies == 2:
        jobs += [(i, u, "second") for i, u, role in jobs
                 if role == "main" and all(s[i][1] >= 53248 for s in snapshots)]
    return jobs


def pending(run):
    return sum(not run.path(v).is_file() for v in run.videos)


def launch(run, jobs, args, retry=False):
    count = pending(run)
    children = []
    for gpu, uuid, role in jobs[:count]:
        tag = f"gpu-{gpu}" + ("-2" if role == "second" else "")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, WORKER_TAG=tag, GPU_ROLE=role,
                   GPU_INDEX=gpu)
        cmd = [sys.executable, "-u", str(HERE/"worker.py"), args.revision]
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        path = run.out / (tag + ".log")
        with path.open("a") as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        children.append((tag, child))
        print(f"{tag} {role} PID {child.pid} -> {path}", flush=True)
    for tag, child in children:
        status = child.wait()
        if status:
            print(f"{tag} exited {status}, see {tag}.log", flush=True)
    if not retry and pending(run):
        # Late failures can leave a lock skipped by every other worker.
        primary = [job for job in jobs if job[2] == "main"]
        if primary:
            print(f"Retrying {pending(run)} missing video(s) once on primary GPUs", flush=True)
            launch(run, primary, args, retry=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("revision")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    primary = devices(os.getenv("GPU_IDS", "5,6,7"))
    extra = devices(os.getenv("EXTRA_GPU_IDS", "0,1,2,3,4"))
    extra = [i for i in extra if i not in primary] if not args.profile else []
    copies = int(os.getenv("PRIMARY_COPIES", "2"))
    if not primary or copies not in (1, 2):
        raise SystemExit("Set GPU_IDS to primary indices and PRIMARY_COPIES to 1 or 2")
    run = Run(args.revision, args.limit)
    if not args.profile and not pending(run):
        return
    try:
        snapshots = [inventory()]
        if extra:
            time.sleep(2)
            snapshots.append(inventory())
    except (OSError, subprocess.SubprocessError) as exc:
        print("GPU inventory unavailable, only trying primary GPUs:", exc)
        jobs = [(i, i, "main") for i in primary if visible(i, i)]
    else:
        jobs = plan(primary, extra, snapshots, copies)
    if not jobs:
        raise SystemExit("No eligible GPUs. Check nvidia-smi and the container's device list.")
    if args.profile:
        os.environ["CUDA_VISIBLE_DEVICES"] = jobs[0][1]
        os.execv(sys.executable, [sys.executable, "-u", str(HERE/"profile_one.py"),
                                  args.revision, str(args.limit or 1)])
    start = time.monotonic()
    before = pending(run)
    launch(run, jobs, args)
    elapsed = time.monotonic() - start
    print(f"New results: {before-pending(run)}, launch through final worker: {elapsed:.1f}s")
    if pending(run):
        raise SystemExit(f"Missing {pending(run)} videos. Inspect {run.out} and retry.")


if __name__ == "__main__":
    main()
