"""One model per physical A100. Only start on visible, explicitly listed devices."""
import csv
import os
import subprocess
import sys
import time

from timing_run import HERE, MIN_FREE_MIB, MAX_UTIL, IDLE_USED_MIB, IDLE_UTIL, require, save


def parse_ids(value):
    ids = value.split(",") if value else []
    require(all(i.isdecimal() and str(int(i)) == i for i in ids) and len(set(ids)) == len(ids),
            f"Invalid GPU list {value!r}")
    return ids


def visible(i, uuid):
    for env in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        value = os.getenv(env, "all")
        if value == "all":
            continue
        ids = value.replace(" ", "").split(",")
        if i not in ids and not any(x.startswith("GPU-") and uuid.startswith(x) for x in ids):
            return False
    return True


def inventory():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.free,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], timeout=12, text=True)
    devices = {}
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        i, uuid, name, free, used, load = (x.strip() for x in row)
        if all(x.isdigit() for x in (free, used, load)):
            devices[i] = dict(index=i, uuid=uuid, name=name, free=int(free), used=int(used), load=int(load))
    return devices


def eligible(gpu):
    return "A100" in gpu["name"] and gpu["free"] >= MIN_FREE_MIB and gpu["load"] <= MAX_UTIL


def idle(gpu):
    return gpu["used"] <= IDLE_USED_MIB and gpu["load"] <= IDLE_UTIL


def plan(ids, snapshots):
    jobs = []
    seen = set()
    for i in ids:
        if any(i not in sample for sample in snapshots):
            print(f"GPU {i} not visible or telemetry unavailable")
            continue
        samples = [sample[i] for sample in snapshots]
        gpu = samples[-1]
        uuid = gpu["uuid"]
        if uuid in seen or not visible(i, uuid) or not all(s["uuid"] == uuid for s in samples):
            continue
        seen.add(uuid)
        ok = all(eligible(s) for s in samples)
        tier = "idle" if all(idle(s) for s in samples) else "shared"
        print(f"GPU {i}: free MiB {[s['free'] for s in samples]}, "
              f"util % {[s['load'] for s in samples]} -> {tier if ok else 'skip'}")
        if ok:
            jobs.append(dict(index=i, uuid=uuid, tier=tier))
    return sorted(jobs, key=lambda j: j["tier"] != "idle")


def assigned(run, job, reserve):
    indices = range(len(run.videos))
    if reserve and job["tier"] == "shared":
        indices = [i for i in indices if i not in run.panel]
    return sorted(indices, key=lambda i: (i not in run.panel, -run.items[run.videos[i]][-1]["time"]))


def candidates():
    main = parse_ids(os.getenv("GPU_IDS", "5,6,7"))
    extra = parse_ids(os.getenv("EXTRA_GPU_IDS", "0,1,2,3,4"))
    ids = main + [i for i in extra if i not in main]
    require(ids, "Empty GPU list")
    snapshots = [inventory()]
    time.sleep(2)
    snapshots.append(inventory())
    return plan(ids, snapshots), snapshots


def dispatch(run):
    import fcntl
    with (run.root / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("009 is already running in this directory")
        started = time.monotonic()
        records = []
        # One fresh scheduling pass for abandoned locks or partial OOM exits.
        for attempt in range(2):
            missing = set(run.missing())
            if not missing:
                break
            jobs, snapshots = candidates()
            if attempt and any(j["tier"] == "idle" for j in jobs):
                jobs = [j for j in jobs if j["tier"] == "idle"]
            require(jobs, "No eligible A100. Check visible GPUs, free memory and load; existing records are safe.")
            reserve = any(j["tier"] == "idle" for j in jobs)
            children = []
            print(f"Pass {attempt+1}, {len(missing)} videos pending; reserve panel for idle cards: {reserve}")
            for job in jobs[:len(missing)]:
                i = job["index"]
                if not missing.intersection(assigned(run, job, reserve)):
                    continue
                log = run.root / f"gpu-{i}.log"
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=i,
                           GPU_TIER=job["tier"], RESERVE_PANEL=str(int(reserve)))
                with log.open("a") as stream:
                    proc = subprocess.Popen([sys.executable, "-u", str(HERE/"run.py"), "worker",
                                             run.config["code"]], env=env, stdout=stream, stderr=subprocess.STDOUT)
                children.append((i, proc))
                print(f"GPU {i}, {job['tier']}, PID {proc.pid}, {log}", flush=True)
            codes = {i: proc.wait() for i, proc in children}
            records.append(dict(snapshots=snapshots, jobs=jobs, exits=codes))
            print("Worker exit codes", codes, "remaining", len(run.missing()), flush=True)
            save(run.root / f"launch-{os.getpid()}.json",
                 dict(passes=records, elapsed_s=time.monotonic()-started))
        require(not run.missing(), f"Incomplete run; check {run.root}/*.log and resume")
        if records:
            print(f"This launch: {time.monotonic()-started:.2f}s including startup and model loads.")
