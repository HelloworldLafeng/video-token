"""Load only the two verified files. No Qwen imports or upstream package installation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import urllib.request

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "upstream.json").read_text(encoding="utf8"))
REVISION = SPEC["revision"]
CACHE = HERE.parents[1] / "assets" / "upstream" / "fluxmem" / REVISION
SIDE, SHORT, MID, THRESHOLD = 14, 8, 64, 0.8
CELLS = SIDE * SIDE


def verified(name, data):
    if hashlib.sha256(data).hexdigest() != SPEC["sha256"][name]:
        raise ValueError(f"FluxMem SHA-256 mismatch: {name}")
    return data


def install(root, name, data):
    verified(name, data)
    tmp = root / f"{name}.{os.getpid()}.tmp"
    tmp.write_bytes(data)
    tmp.replace(root / name)


def prepare(root=CACHE):
    root.mkdir(parents=True, exist_ok=True)
    repo, folder = SPEC["repo"], SPEC["directory"]
    missing = []
    for name in SPEC["sha256"]:
        try:
            verified(name, (root / name).read_bytes())
            continue
        except (OSError, ValueError):
            pass
        url = f"https://raw.githubusercontent.com/{repo}/{REVISION}/{folder}/{name}"
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                install(root, name, response.read())
        except (OSError, ValueError) as exc:
            print("Raw download failed, trying git:", exc, flush=True)
            missing.append(name)
    if missing:
        with tempfile.TemporaryDirectory(dir=root) as work:
            git = ["git", "-C", work]
            subprocess.run(git + ["init", "--bare", "-q"], check=True)
            for remote in (f"git@github.com:{repo}.git", f"https://github.com/{repo}.git"):
                try:
                    subprocess.run(git + ["fetch", "--depth=1", "--no-tags", remote, REVISION],
                                   env=dict(os.environ, GIT_TERMINAL_PROMPT="0",
                                            GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=12"),
                                   check=True, timeout=100)
                    break
                except (OSError, subprocess.SubprocessError) as exc:
                    print("Git fallback:", exc)
            else:
                raise RuntimeError(f"Cache verified FluxMem sources in {root} and retry")
            for name in missing:
                install(root, name, subprocess.check_output(git + ["show", f"{REVISION}:{folder}/{name}"]))
    print(f"FluxMem source verified: {REVISION} ({root})", flush=True)


def load_class(root=CACHE):
    # Do not run a downloaded __init__.py or trust cached bytecode.
    files = {n: verified(n, (root / n).read_bytes()) for n in SPEC["sha256"]}
    package = "_fluxmem_011"
    sys.modules[package] = types.ModuleType(package)
    sys.modules[package].__path__ = []
    for name in ("utils", "fluxmem"):
        module = types.ModuleType(f"{package}.{name}")
        module.__package__ = package
        module.__file__ = str(root / f"{name}.py")
        sys.modules[module.__name__] = module
        exec(compile(files[f"{name}.py"], module.__file__, "exec"), module.__dict__)
    return sys.modules[f"{package}.fluxmem"].FluxMem
