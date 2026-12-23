"""Pinned model weights and reviewed upstream files. No other checkpoints required."""
import hashlib
import os
import subprocess
import sys
import tempfile
import types

import requests

from plan024 import HERE, LOCK, MODEL, ROOT, ovo, require, upstream
import download as dl

HERMES = LOCK["hermes"]
SOURCE = ovo.ASSETS/"upstream"/"hermes"/HERMES["revision"]


def fetch_qwen():
    endpoint = (os.getenv("HF_ENDPOINT") or (ROOT/"scripts/hf-endpoint").read_text().strip()).rstrip("/")
    MODEL.mkdir(parents=True,exist_ok=True)
    missing = []
    for name,(size,key) in LOCK["files"].items():
        path = MODEL/name
        if path.exists():
            dl.check_file(path,key,size)
        else:
            missing.append((name,size,key))
    if not missing:
        print("Qwen2.5-VL-7B verified locally")
        return
    reserve = 10*dl.GIB
    with requests.Session() as session:
        # The revision and every file digest come from the checked-in Hub manifest.
        for name,size,key in missing:
            part = MODEL/(name+"."+key+".part")
            offset = part.stat().st_size if part.exists() else 0
            require(offset <= size, f"Check partial {part}")
            dl.check_space(MODEL,size-offset,reserve)
            print(f"024 {endpoint} {name} {offset/dl.MIB:.1f}/{size/dl.MIB:.1f} MiB")
            url = f"{endpoint}/{LOCK['model']}/resolve/{LOCK['revision']}/{name}"
            dl.retry(lambda: dl.transfer(session,url,part,size,reserve,0))
            dl.check_file(part,key,size)
            os.replace(part,MODEL/name)


def fetch_ovo():
    sys.path.insert(0,str(HERE.parent/"001-anchor-context"))
    try:
        from prepare import prepare
        from data import ready
        try:
            items = ovo.roster()
            if all(ready(ovo.DATA/"videos"/name) for name in items):
                return
        except (OSError, ValueError):
            pass
        # Use the dataset part of 001 only, never the OneVision loader.
        prepare("ovo-bench",None)
        require(all(ready(ovo.DATA/"videos"/name) for name in ovo.roster()), "OVO assets missing")
    finally:
        sys.path.pop(0)


def fetch_hermes():
    repo,rev = HERMES["repo"], HERMES["revision"]
    missing = []
    def put(rel,content):
        require(hashlib.sha256(content).hexdigest()==HERMES["sha256"][rel], f"Wrong HERMES hash: {rel}")
        file = SOURCE/rel
        file.parent.mkdir(parents=True,exist_ok=True)
        tmp = file.with_suffix(".part")
        tmp.write_bytes(content)
        os.replace(tmp,file)
    for rel,digest in HERMES["sha256"].items():
        file = SOURCE/rel
        if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == digest:
            continue
        try:
            r = requests.get(f"https://raw.githubusercontent.com/{repo}/{rev}/{rel}",timeout=(10,30))
            r.raise_for_status()
            put(rel,r.content)
        except (requests.RequestException, ValueError):
            missing.append(rel)
    if missing:
        SOURCE.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SOURCE) as work:
            git = ["git","-C",work]
            subprocess.run(git+["init","--bare","-q"],check=True)
            subprocess.run(git+["fetch","--depth=1",f"git@github.com:{repo}.git",rev],
                           env=dict(os.environ,GIT_TERMINAL_PROMPT="0"),timeout=160,check=True)
            for rel in missing:
                put(rel,subprocess.check_output(git+["show",f"{rev}:{rel}"]))


def load_hermes():
    # The original absolute import path is isolated to one HERMES worker.
    sys.modules["inference"] = types.ModuleType("inference")
    sys.modules["inference"].__path__ = []
    for stem in ("abstract_hermes","reindex_3d","qwenvl_hermes"):
        rel = f"inference/{stem}.py"
        content = (SOURCE/rel).read_bytes()
        require(hashlib.sha256(content).hexdigest()==HERMES["sha256"][rel], f"Unverified {rel}")
        name = "inference."+stem
        mod = types.ModuleType(name)
        mod.__file__ = str(SOURCE/rel)
        mod.__package__ = "inference"
        sys.modules[name] = mod
        exec(compile(content,mod.__file__,"exec"),mod.__dict__)
    return mod


def prepare():
    import fcntl
    ovo.ASSETS.mkdir(parents=True,exist_ok=True)
    with (ovo.ASSETS/".prepare-001.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fetch_ovo()
        upstream.prepare()
        fetch_hermes()
        fetch_qwen()
    print("024 OVO, HERMES, FluxMem and Qwen weights verified")


if __name__ == "__main__":
    prepare()
