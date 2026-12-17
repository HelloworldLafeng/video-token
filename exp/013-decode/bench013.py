"""Serial, cold-process trials. Only verified NVDEC is allowed into the hardware column."""
import csv
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from plan013 import CPU, CPU_AV, DEPS, GPU_AV, HERE, METHODS, ROUNDS, order, ovo, require, save, verify_history
from decode013 import difference


def choose_gpu(inventory, allowed, env):
    def visible(index, uuid):
        for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
            tokens = env.get(key, "all").replace(" ", "").split(",")
            if ("all" not in tokens and index not in tokens
                    and not any(t.startswith("GPU-") and uuid.startswith(t) for t in tokens)):
                return False
        return True
    choices = []
    for row in inventory:
        index, uuid, name, free, load, driver = [v.strip() for v in row]
        if (index in allowed and visible(index, uuid) and free.isdecimal() and load.isdecimal()
                and int(free) >= 2048 and int(load) <= 25):
            choices.append(dict(index=index, uuid=uuid, name=name, free=int(free), load=int(load), driver=driver))
    return min(choices, key=lambda g: (g["load"], -g["free"], allowed.index(g["index"])), default=None)


def gpu_info(previous=None):
    fields = "index,uuid,name,memory.free,utilization.gpu,driver_version"
    result = subprocess.check_output(["nvidia-smi", "--query-gpu="+fields, "--format=csv,noheader,nounits"],
                                     text=True, timeout=15, stderr=subprocess.STDOUT)
    allowed = os.getenv("GPU_IDS", "5,6,7").replace(" ", "").split(",")
    devices = list(csv.reader(result.splitlines()))
    if previous is not None:
        devices = [r for r in devices if r[1].strip() == previous["uuid"]]
    return choose_gpu(devices, allowed, os.environ)


def install_hw():
    # Keep the old PyAV and bundled FFmpeg libraries in the shared environment untouched.
    import fcntl
    DEPS.parent.mkdir(parents=True, exist_ok=True)
    with (DEPS.parent / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not DEPS.exists():
            with tempfile.TemporaryDirectory(dir=DEPS.parent) as temp:
                target = Path(temp)/"wheel"
                subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                                "--no-deps", "--only-binary=:all:", "--retries", "2", "--timeout", "35",
                                "--index-url", "https://mirrors.aliyun.com/pypi/simple/",
                                "--target", str(target), "av=="+GPU_AV], check=True, timeout=240)
                target.rename(DEPS)
        probe = ("import sys;sys.path.insert(0,sys.argv[1]);import av;"
                 "from av.codec.hwaccel import HWAccel,hwdevices_available;"
                 "print(av.__version__,hwdevices_available());"
                 "sys.exit(0 if av.__version__==sys.argv[2] and 'cuda' in hwdevices_available() else 1)")
        subprocess.run([sys.executable, "-c", probe, str(DEPS), GPU_AV], timeout=30, check=True)


def environment():
    import av
    require(av.__version__ == CPU_AV, "Activate the shared PyAV 13.1.0 environment")
    state = dict(cpu_av=av.__version__, cpu_libs=av.library_versions, python=platform.python_version(),
                 platform=platform.platform(), cpu_count=os.cpu_count(),
                 available_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)
    if os.getenv("NVDEC", "1") == "0":
        return dict(state, gpu=None, skip="NVDEC disabled by NVDEC=0")
    try:
        gpu = gpu_info()
        if not gpu:
            return dict(state, gpu=None, skip="No eligible visible GPU in GPU_IDS")
        install_hw()
        return dict(state, gpu=gpu, gpu_av=GPU_AV)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(state, gpu=None, skip=f"{type(exc).__name__}: {exc}"[:500])


def invoke(entry, method, hardware, timeout=600):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=hardware["uuid"] if method == "nvdec" else "")
    job = dict(path=str(ovo.DATA/"videos"/entry["video"]), questions=entry["questions"])
    cmd = [sys.executable, "-u", str(HERE/"decode013.py"), method]
    try:
        p = subprocess.run(cmd, input=json.dumps(job), env=env, capture_output=True, timeout=timeout,
                           encoding="utf8", errors="replace")
        if p.returncode:
            raise RuntimeError(f"exit={p.returncode} {p.stderr[-700:]}")
        value = json.loads(p.stdout)
        require(value["method"] == method and value["info"]["hardware"] == (method == "nvdec"),
                "Backend mismatch")
        require(value["info"]["av"] == (GPU_AV if method == "nvdec" else CPU_AV), "Backend version mismatch")
        require(all(0 < value[k] < math.inf for k in ("decode_s", "rgb_s")), "Invalid timing")
        return value
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        if method == "default":
            raise RuntimeError(f"Reference failed on {entry['video']}: {exc}") from exc
        return dict(method=method, error=str(exc)[-800:])


def run_video(entry, ordinal, gpu):
    # One full, untimed reference pass warms the filesystem and freezes exact per-frame expectations.
    ref = invoke(entry, "default", None)
    history = verify_history(entry, ref)
    active = METHODS if gpu else tuple(CPU)
    measurements = []
    for repeat in range(ROUNDS):
        for method in order(ordinal, repeat, active):
            trial = invoke(entry, method, gpu)
            trial["repeat"] = repeat
            if "error" not in trial:
                reason = difference(ref, trial)
                if reason:
                    require(method != "default", f"Non-reproducible baseline: {reason}")
                    trial["mismatch"] = reason
                trial["n"] = len(trial["samples"])
            state = trial.get("error") or trial.get("mismatch") or "exact"
            print(f"video={entry['index']} pass={repeat+1} {method}: {state} "
                  f"decode={trial.get('decode_s',0):.3f}s rgb={trial.get('rgb_s',0):.3f}s", flush=True)
            measurements.append(trial)
    return dict(entry=entry, history=history, reference=ref, trials=measurements)


def checkpoint(run, entry):
    return run.root / f"video-{entry['index']:04d}.json"


def launch(run):
    import fcntl
    run.root.mkdir(parents=True, exist_ok=True)
    with (run.root/".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("013 is already running in this directory")
        meta = run.root/"environment.json"
        resume = meta.exists()
        if not resume:
            save(meta, dict(identity=run.identity, runtime=environment()))
        state = run.runtime()
        gpu = state["gpu"]
        print("013 NVDEC", {k: v for k, v in gpu.items() if k != "uuid"} if gpu else state["skip"], flush=True)
        if resume and gpu and any(not checkpoint(run, e).exists() for e in run.entries):
            require(gpu_info(gpu), "Previous GPU is unavailable. Retry later or set a new RUN_TAG.")
        for i, entry in enumerate(run.entries):
            path = checkpoint(run, entry)
            if path.exists():
                run.read(entry)
                continue
            print(f"013 video {i+1}/{len(run.entries)}: {entry['video']}", flush=True)
            result = run_video(entry, i, gpu)
            save(path, dict(identity=run.identity, **result))
