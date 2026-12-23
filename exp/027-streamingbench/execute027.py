"""One independent pass per row. Isolate the two Transformers installations by process."""
import os
import subprocess
import sys
import time
import traceback

from plan027 import HERE, ROWS, ov, require, save
import execute014
import execute024
import execute026
from execute014 import DecodeTimer, YieldGPU, assigned, candidates, replay
from verify027 import file_info, frames, initialize


def load(run,key,job):
    from importlib.metadata import version
    group = "onevision" if key.startswith("ov_") else "qwen"
    require(version("transformers")==run.config[group]["transformers"], "Wrong backbone environment")
    if group=="onevision":
        return execute014.load_model(run,ROWS[key],job)
    if key=="qwen_vaster":
        return execute026.load(run,job)
    return execute024.load(run,ROWS[key],job)


def measure(run,key,i,job,backend,monitor):
    import torch
    from adapters import now
    ref,path,video = run.verified[i],run.source(i),run.videos[i]
    require(file_info(path) == ref["source"], f"Video changed: {video}")
    qs = run.items[video]
    backend.release()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    monitor.begin()
    info = {}
    timer = DecodeTimer()
    stream = frames(i,path,qs[-1]["time"],info)
    row = replay(backend,timer.samples(stream),qs,now,video)
    monitor.check()
    require(info==ref["info"] and file_info(path)==ref["source"], "Decoder or source drift")
    row.update(row=key, method=ROWS[key], run=run.identity, video=video, input_digest=ref["digest"],
               decoder=ov.DECODER, decode_s=timer.seconds, reserved_panel=i in run.panel,
               peak_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
               gpu=torch.cuda.get_device_name(), gpu_index=job["index"], gpu_class=monitor.gpu_class,
               min_free_mib=monitor.min_free, max_outside_mib=monitor.max_external,
               torch=str(torch.__version__))
    if key in ("ov_vaster","ov_fluxmem"):
        row["single_readouts"] = backend.forwards
    if key=="ov_vaster":
        row["arm"] = "E"
    return run.validate(key,i,row)


def worker(run,key):
    import fcntl
    import torch
    initialize(run)
    job = dict(index=os.environ["GPU_INDEX"],uuid=os.environ["CUDA_VISIBLE_DEVICES"],
               tier=os.environ["GPU_TIER"])
    backend = None
    try:
        with torch.inference_mode():
            for i in assigned(run,job,os.environ["RESERVE_PANEL"]=="1"):
                path = run.path(key,i)
                if path.is_file():
                    continue
                if backend is None:
                    backend,monitor = load(run,key,job)
                with path.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if path.is_file():
                        continue
                    error = path.with_suffix(".error")
                    try:
                        row = measure(run,key,i,job,backend,monitor)
                        save(path,row)
                        error.unlink(missing_ok=True)
                        print(f"027 {key} {row['video']} frames={row['frames']} wall={row['wall_s']:.3f}s")
                    except Exception:
                        error.write_text(traceback.format_exc(),encoding="utf8")
                        raise
    except (YieldGPU,torch.cuda.OutOfMemoryError) as exc:
        print("027 releasing GPU, completed videos kept",exc)
        raise SystemExit(75)


def worker_env(job,reserve,key):
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=job["uuid"],GPU_INDEX=job["index"],
               GPU_TIER=job["tier"],RESERVE_PANEL=str(int(reserve)),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    env.pop("PYTHONPATH",None)
    if key.startswith("qwen_"):
        env["PYTHONPATH"] = env["QWEN_DEPS"]
    return env


def dispatch(run):
    total = len(run.videos)
    cap = min(int(os.getenv("MAX_GPUS","4")),max(1,len(os.sched_getaffinity(0))//8))
    require(cap>0,"MAX_GPUS must be positive")
    for pos,key in enumerate(ROWS,1):
        (run.root/key).mkdir(exist_ok=True)
        print(f"027 [{pos}/{len(ROWS)}] {key} {total-len(run.missing(key))}/{total} complete")
        for attempt in range(3):
            pending = set(run.missing(key))
            if not pending:
                break
            jobs,snapshots = candidates()
            jobs = [j for j in jobs if all(s[j["index"]]["free"]>=ov.MIN_FREE for s in snapshots)]
            if attempt and any(j["tier"]=="idle" for j in jobs):
                jobs = [j for j in jobs if j["tier"]=="idle"]
            jobs = jobs[:min(cap,len(pending))]
            if not jobs:
                print("No eligible A100 with 29 GiB free. Waiting 60s.")
                time.sleep(60)
                continue
            reserve = any(j["tier"]=="idle" for j in jobs)
            children = {}
            for job in jobs:
                if not pending.intersection(assigned(run,job,reserve)):
                    continue
                gpu = job["index"]
                log = run.root/f"{key}-gpu-{gpu}.log"
                cmd = [sys.executable,"-u",str(HERE/"main027.py"),"worker",run.config["code"],key]
                if run.exclude_332:
                    cmd.append("--exclude-332")
                with log.open("a") as out:
                    children[gpu] = subprocess.Popen(cmd,env=worker_env(job,reserve,key),
                                                     stdout=out,stderr=subprocess.STDOUT)
                print(f"027 {key} GPU {gpu} {job['tier']} PID {children[gpu].pid} -> {log}")
            codes = {gpu:proc.wait() for gpu,proc in children.items()}
            save(run.root/f"launch-{key}-{os.getpid()}-{attempt}.json",dict(jobs=jobs,snapshots=snapshots,exits=codes))
            for gpu,rc in codes.items():
                if rc:
                    print((run.root/f"{key}-gpu-{gpu}.log").read_text(encoding="utf8",errors="replace")[-2100:])
            print(f"027 {key} remaining {len(run.missing(key))}/{total}")
        require(not run.missing(key),f"Unfinished {key}. Resume with start.sh. See {run.root}")
        for i in run.indices:
            run.read(key,i)
