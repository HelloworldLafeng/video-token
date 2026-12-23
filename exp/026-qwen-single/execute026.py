"""One independent process per A100, with 014 replay and 024 GPU admission."""
import os
import subprocess
import sys
import traceback

from plan026 import HERE, METHOD, require, save
from execute024 import (GIB, MIN_FREE, Monitor, YieldGPU, assigned, candidates, idle,
                        inventory, measure, warmup)


def load(run,job):
    import fcntl
    import torch
    from backend026 import SingleBackend
    with (run.root/".load.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        gpu = inventory().get(job["index"])
        if (not gpu or gpu["uuid"]!=job["uuid"] or gpu["free"]<MIN_FREE or gpu["load"]>25
                or (job["tier"]=="idle" and not idle(gpu))):
            raise YieldGPU("Device availability changed")
        with open("/proc/meminfo") as src:
            available = next((int(l.split()[1]) for l in src if l.startswith("MemAvailable:")),None)
        if available is not None and available<19*1024**2:
            raise YieldGPU("Insufficient host RAM")
        torch.manual_seed(42)
        free,total = torch.cuda.mem_get_info()
        if free<27*GIB:
            raise YieldGPU("Insufficient free GPU memory")
        torch.cuda.set_per_process_memory_fraction(min(free-2*GIB,60*GIB)/total,0)
        monitor = Monitor(torch.cuda,job["tier"])
        monitor.begin()
        backend = SingleBackend(monitor)
    warmup(backend)
    return backend,monitor


def worker(run):
    import fcntl
    import torch
    job = dict(index=os.environ["GPU_INDEX"],uuid=os.environ["CUDA_VISIBLE_DEVICES"],
               tier=os.environ["GPU_TIER"])
    run.initialize()
    backend = None
    try:
        with torch.inference_mode():
            for i in assigned(run,job,os.environ["RESERVE_PANEL"]=="1"):
                path = run.path(METHOD,i)
                if path.is_file():
                    continue
                with path.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if path.is_file():
                        continue
                    if backend is None:
                        backend,monitor = load(run,job)
                    error = path.with_suffix(".error")
                    try:
                        row = measure(run,METHOD,i,job,backend,monitor)
                        save(path,row)
                        error.unlink(missing_ok=True)
                        print(f"026 video={i} frames={row['frames']} wall={row['wall_s']:.3f}s")
                    except Exception:
                        error.write_text(traceback.format_exc(),encoding="utf8")
                        raise
    except (YieldGPU,torch.cuda.OutOfMemoryError) as exc:
        print("Releasing GPU",exc)
        raise SystemExit(75)


def dispatch(run):
    cap = min(int(os.getenv("MAX_GPUS","4")),max(1,len(os.sched_getaffinity(0))//8))
    require(cap>0,"Invalid GPU limit")
    (run.root/METHOD).mkdir(exist_ok=True)
    for attempt in range(2):
        pending = set(run.missing(METHOD))
        if not pending:
            return
        jobs,snapshots = candidates()
        jobs = [j for j in jobs if all(s[j["index"]]["free"]>=MIN_FREE for s in snapshots)]
        if attempt and any(j["tier"]=="idle" for j in jobs):
            jobs = [j for j in jobs if j["tier"]=="idle"]
        jobs = jobs[:min(cap,len(pending))]
        require(jobs,"No eligible A100 with 29 GiB free. Restart to resume.")
        reserve = any(j["tier"]=="idle" for j in jobs)
        children = {}
        for job in jobs:
            if not pending.intersection(assigned(run,job,reserve)):
                continue
            i = job["index"]
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=job["uuid"],GPU_INDEX=i,
                       GPU_TIER=job["tier"],RESERVE_PANEL=str(int(reserve)))
            cmd = [sys.executable,"-u",str(HERE/"main026.py"),"worker",run.config["code"]]
            log = run.root/f"gpu-{i}.log"
            with log.open("a") as out:
                children[i] = subprocess.Popen(cmd,env=env,stdout=out,stderr=subprocess.STDOUT)
            print("026",job["tier"],"PID",children[i].pid,log)
        codes = {i:child.wait() for i,child in children.items()}
        save(run.root/f"launch-{os.getpid()}-{attempt}.json",dict(jobs=jobs,snapshots=snapshots,exits=codes))
        for i,rc in codes.items():
            if rc:
                print((run.root/f"gpu-{i}.log").read_text(encoding="utf8",errors="replace")[-2000:])
        print("026 remaining",len(run.missing(METHOD)))
    require(not run.missing(METHOD), f"Unfinished 026. See {run.root}.")
