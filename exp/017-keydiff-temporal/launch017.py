"""Use the same A100 eligibility checks as 016, with one paired process per card."""
import os
import subprocess
import sys

from plan017 import HERE, require
from launch016 import candidates


def dispatch(run):
    cap = int(os.getenv("MAX_GPUS","4"))
    require(cap >= 1,"MAX_GPUS must be positive")
    for attempt in range(2):
        remaining = run.pending()
        if not remaining:
            return
        jobs = candidates()[:min(len(remaining),cap)]
        require(jobs,"No eligible A100 with 21 GiB free. Check GPU_IDS or resume later.")
        children = {}
        print(f"017 pass {attempt+1}, pending {len(remaining)}/{len(run.videos)}",flush=True)
        for gpu,uuid in jobs:
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,GPU_INDEX=gpu)
            log = run.out/f"gpu-{gpu}.log"
            with log.open("a") as stream:
                children[gpu] = subprocess.Popen([sys.executable,"-u",str(HERE/"main017.py"),"worker",
                                                  run.config["code"]],env=env,stdout=stream,stderr=subprocess.STDOUT)
            print(f"GPU {gpu} PID {children[gpu].pid} -> {log}",flush=True)
        codes = {gpu:p.wait() for gpu,p in children.items()}
        print("Worker exits",codes,"remaining",len(run.pending()),flush=True)
        for gpu,code in codes.items():
            if code:
                with (run.out/f"gpu-{gpu}.log").open(encoding="utf8",errors="replace") as f:
                    print("".join(f.readlines()[-12:]))
    require(not run.pending(),f"Incomplete 017, see {run.out}/*.error and gpu-*.log")
