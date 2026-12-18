"""Independent CUDA workers, one per visible A100. All readouts share their prefill."""
import csv
import os
import subprocess
import sys
import time

from plan016 import HERE, require


def inventory():
    raw = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"],text=True,timeout=15)
    devices = {}
    for row in csv.reader(raw.splitlines()):
        i,uuid,name,free,load = [v.strip() for v in row]
        if "A100" in name and free.isdecimal() and load.isdecimal():
            devices[i] = (uuid,int(free),int(load))
    return devices


def eligible(gpu, state):
    if gpu not in state:
        return False
    uuid,free,load = state[gpu]
    for env in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES"):
        ids = os.getenv(env,"all").replace(" ","").split(",")
        if "all" not in ids and gpu not in ids and not any(i.startswith("GPU-") and uuid.startswith(i) for i in ids):
            return False
    return free >= 21*1024 and load <= 25


def check_device(gpu):
    current = inventory()
    require(eligible(gpu,current) and os.environ["CUDA_VISIBLE_DEVICES"] == current[gpu][0],
            "GPU availability changed while waiting for model load")


def candidates():
    raw = os.getenv("GPU_IDS","5,6,7")+","+os.getenv("EXTRA_GPU_IDS","0,1,2,3,4")
    ids = list(dict.fromkeys(i.strip() for i in raw.split(",") if i.strip()))
    require(ids and all(i.isdecimal() for i in ids), "Invalid GPU indices")
    first = inventory()
    time.sleep(2)
    second = inventory()
    ok = [i for i in ids if eligible(i,first) and eligible(i,second) and first[i][0]==second[i][0]]
    ok.sort(key=lambda i:-min(first[i][1],second[i][1]))
    print("Eligible GPUs (index, free MiB, load)", [(i,*second[i][1:]) for i in ok],flush=True)
    return [(i,second[i][0]) for i in ok]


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
        print(f"016 pass {attempt+1}, pending {len(remaining)}/{len(run.videos)}",flush=True)
        for gpu,uuid in jobs:
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,GPU_INDEX=gpu)
            log = run.out/f"gpu-{gpu}.log"
            with log.open("a") as stream:
                children[gpu] = subprocess.Popen([sys.executable,"-u",str(HERE/"main016.py"),"worker",
                                                  run.config["code"]],env=env,stdout=stream,stderr=subprocess.STDOUT)
            print(f"GPU {gpu} PID {children[gpu].pid} -> {log}",flush=True)
        codes = {gpu:p.wait() for gpu,p in children.items()}
        print("Worker exits",codes,"remaining",len(run.pending()),flush=True)
        for gpu,code in codes.items():
            if code:
                with (run.out/f"gpu-{gpu}.log").open(encoding="utf8",errors="replace") as f:
                    print("".join(f.readlines()[-12:]))
    require(not run.pending(),f"Incomplete 016, see {run.out}/*.error and gpu-*.log")
