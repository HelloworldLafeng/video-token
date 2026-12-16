"""010 is an accuracy study. Idle cards can share two processes, occupied cards get at most one."""
import json
import os
import subprocess
import sys
import time

from design import HERE, require, save
from schedule import candidates, eligible, idle
from worker import YieldGPU


def plan(jobs, copies, retry=False):
    require(copies in (1, 2), "IDLE_COPIES must be 1 or 2")
    if retry:
        available = [j for j in jobs if j["tier"] == "idle"] or jobs
        return [dict(j, slot=1) for j in available]
    first = [dict(j, slot=1) for j in jobs]
    # A second slot is allowed only on a card that was idle on both snapshots.
    second = [dict(j, slot=2) for j in jobs if copies == 2 and j["tier"] == "idle"]
    return first + second


def recheck(job, gpu, peer):
    if not gpu or gpu["uuid"] != job["uuid"]:
        raise YieldGPU("GPU is no longer visible")
    if job["tier"] == "shared":
        if not eligible(gpu):
            raise YieldGPU(f"shared card now has {gpu['free']} MiB free, {gpu['load']}% busy")
    elif peer:
        if gpu["free"] < 32*1024 or gpu["used"] > 28*1024:
            raise YieldGPU(f"insufficient room for a second instance: {gpu['free']} MiB free")
    elif not eligible(gpu) or not idle(gpu):
        raise YieldGPU(f"initially idle card now has {gpu['free']} MiB free, {gpu['load']}% busy")


def dispatch(run):
    import fcntl
    copies = int(os.getenv("IDLE_COPIES", "2"))
    with (run.root / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("010 is already running")
        stamp = time.time_ns()
        started = time.monotonic()
        for attempt in range(2):
            missing = run.pending()
            if not missing:
                return
            available, snapshots = candidates()
            jobs = plan(available, copies, retry=bool(attempt))[:len(missing)]
            record = dict(snapshots=snapshots, workers=[], pending=len(missing))
            log = run.root / f"launch-{stamp}-{attempt}.json"
            save(log, record)
            require(jobs, "No eligible A100. Check nvidia-smi and device masks.")
            children = []
            print(f"Pass {attempt+1}: {len(missing)} pending, {len(jobs)} workers", flush=True)
            for job in jobs:
                tag = f"gpu-{job['index']}-{job['slot']}"
                name = f"{stamp}-{attempt}-{tag}"
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=job["uuid"], JOB_TAG=tag,
                           GPU_JOB=json.dumps(job), JOB_RUN=name)
                with (run.root / (tag+".log")).open("a") as stream:
                    proc = subprocess.Popen([sys.executable, "-u", str(HERE/"main.py"), "worker",
                                             run.config["code"]], env=env, stdout=stream, stderr=subprocess.STDOUT)
                children.append((proc, name))
                print(f"{tag} {job['tier']} PID {proc.pid}", flush=True)
            for proc, name in children:
                code = proc.wait()
                status = run.root / f"exit-{name}.json"
                detail = json.loads(status.read_text()) if status.exists() else {}
                record["workers"].append(dict(name=name, code=code, **detail))
                print(name, "exit", code, detail.get("reason", "see log"), flush=True)
            record["remaining"] = len(run.pending())
            record["elapsed_from_start_s"] = time.monotonic()-started
            save(log, record)
            print("Remaining videos:", record["remaining"], flush=True)
        require(not run.pending(), f"Incomplete run. Check {run.root}/*.log and resume.")
