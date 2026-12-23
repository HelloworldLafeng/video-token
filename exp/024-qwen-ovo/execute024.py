"""Three isolated workers using 014 replay, timings and A100 scheduling."""
import os
import subprocess
import sys
import traceback

from plan024 import HERE, METHODS, require, save
from execute014 import (GIB, MIN_FREE, Monitor, YieldGPU, assigned, candidates, idle,
                        inventory, measure)


def warmup(backend):
    from PIL import Image
    import torch
    # Synthetic preview, subsequent true pair, compression and second read.
    backend.reset("warmup")
    frames = [Image.new("RGB",(392,392),(11*i%256,37*i%256,13*i%256)) for i in range(80)]
    q = dict(id="warmup",text="Is the scene red?",options=["Yes","No"])
    backend.write(frames[:1])
    backend.answer(q)
    backend.write(frames[1:16])
    for start in range(16,80,16):
        backend.write(frames[start:start+16])
    first = backend.answer(q)
    check = backend.read_stats().copy()
    again = backend.answer(q)
    require(first == again and check["visual_tokens"] == backend.stats["visual_tokens"]
            and check.get("layout_sha256") == backend.stats.get("layout_sha256"),
            "Synthetic read contaminated subsequent memory")
    torch.cuda.synchronize()
    backend.release()


def load(run, method, job):
    import fcntl
    import torch
    from backend024 import Backend
    with (run.root/".load.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        gpu = inventory().get(job["index"])
        if (not gpu or gpu["uuid"]!=job["uuid"] or gpu["free"]<MIN_FREE or gpu["load"]>25
                or (job["tier"]=="idle" and not idle(gpu))):
            raise YieldGPU("Device availability changed")
        with open("/proc/meminfo") as src:
            available = next((int(l.split()[1]) for l in src if l.startswith("MemAvailable:")),None)
        if available is not None and available < 19*1024**2:
            raise YieldGPU("Insufficient host RAM")
        torch.manual_seed(42)
        free,total = torch.cuda.mem_get_info()
        if free<27*GIB:
            raise YieldGPU("Insufficient free GPU memory")
        torch.cuda.set_per_process_memory_fraction(min(free-2*GIB,60*GIB)/total,0)
        monitor = Monitor(torch.cuda,job["tier"])
        monitor.begin()
        backend = Backend(method,monitor)
    warmup(backend)
    return backend,monitor


def worker(run, method):
    import fcntl
    import torch
    job = dict(index=os.environ["GPU_INDEX"],uuid=os.environ["CUDA_VISIBLE_DEVICES"],
               tier=os.environ["GPU_TIER"])
    require(method in METHODS, "Unexpected method")
    run.initialize()
    backend = None
    try:
        with torch.inference_mode():
            for i in assigned(run,job,os.environ["RESERVE_PANEL"]=="1"):
                if i not in run.indices:
                    continue
                path = run.path(method,i)
                if path.is_file():
                    continue
                if backend is None:
                    backend, monitor = load(run,method,job)
                path.parent.mkdir(exist_ok=True,parents=True)
                with path.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if path.is_file():
                        continue
                    error = path.with_suffix(".error")
                    try:
                        row = measure(run,method,i,job,backend,monitor)
                        save(path,row)
                        error.unlink(missing_ok=True)
                        print(f"{method} {i} frames={row['frames']} wall={row['wall_s']:.3f}s")
                    except Exception:
                        error.write_text(traceback.format_exc(),encoding="utf8")
                        raise
    except (YieldGPU,torch.cuda.OutOfMemoryError) as exc:
        print("Releasing GPU",exc)
        raise SystemExit(75)


def dispatch(run):
    cpus = len(os.sched_getaffinity(0))
    cap = min(int(os.getenv("MAX_GPUS","4")),max(1,cpus//8))
    require(cap>0, "Invalid GPU limit")
    for method in METHODS:
        for attempt in range(2):
            pending = set(run.missing(method))
            if not pending:
                break
            jobs, snapshots = candidates()
            jobs = [j for j in jobs if all(s[j["index"]]["free"]>=MIN_FREE for s in snapshots)]
            jobs = jobs[:min(cap,len(pending))]
            require(jobs,"No eligible A100 with 29 GiB free. Checkpoint files are safe.")
            reserve = any(j["tier"]=="idle" for j in jobs)
            children = {}
            for job in jobs:
                if not pending.intersection(assigned(run,job,reserve)):
                    continue
                i = job["index"]
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=job["uuid"], GPU_INDEX=i,
                           GPU_TIER=job["tier"],RESERVE_PANEL=str(int(reserve)))
                cmd = [sys.executable,"-u",str(HERE/"main024.py"),"worker",run.config["code"],method]
                if run.pilot:
                    cmd.append("--pilot")
                log = run.root/f"{method}-gpu-{i}.log"
                with log.open("a") as out:
                    children[i] = subprocess.Popen(cmd,env=env,stdout=out,stderr=subprocess.STDOUT)
                print(method,job["tier"],"PID",children[i].pid,log)
            codes = {i:p.wait() for i,p in children.items()}
            save(run.root/f"launch-{method}-{os.getpid()}-{attempt}.json",
                 dict(jobs=jobs,snapshots=snapshots,exits=codes))
            for i,rc in codes.items():
                if rc:
                    log = run.root/f"{method}-gpu-{i}.log"
                    print(log.read_text(encoding="utf8",errors="replace")[-2200:])
            print(method,"remaining",len(run.missing(method)))
        require(not run.missing(method), f"Unfinished {method}. See {run.root}.")
