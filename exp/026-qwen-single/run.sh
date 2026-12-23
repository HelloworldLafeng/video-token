#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/026-qwen-single
prior=exp/024-qwen-ovo
action=${1:-status}
case "$action" in
  prepare|run|run-submit|status|report|submit) ;;
  *) echo "Usage: bash $exp/run.sh {prepare|run|run-submit|status|report|submit}" >&2; exit 2 ;;
esac
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
base=${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}
source /opt/conda/etc/profile.d/conda.sh
conda activate "$base/envs/video-token"
export HF_ENDPOINT="$endpoint" HF_HOME="${HF_HOME:-$PWD/assets/.hf}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
unset PYTHONPATH LIMIT_VIDEOS METHODS FPS HF_TOKEN HUGGING_FACE_HUB_TOKEN
files=("$exp"/*.py "$exp"/*.sh "$prior"/*.py "$prior/requirements.txt" "$prior/sources.json"
       "$prior"/results/*.json exp/025-epm-audit/results/*.json
       exp/0{01,06,07,08,09,10,11,12,13,14}-*/*.py
       exp/0{07,08,09,10,11,12,14}-*/results/*.json exp/001-anchor-context/requirements.txt
       exp/007-ovo-baselines/upstream.json exp/011-fluxmem/upstream.json
       scripts/mlvu/download.py scripts/setup-env.sh scripts/hf-endpoint)
git diff --quiet HEAD -- "${files[@]}" || { echo "026 code differs from HEAD"; exit 1; }
revision=$(git log -1 --format=%H -- "${files[@]}")
if [[ $action == prepare || $action == run || $action == run-submit ]]; then
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    # Share 024's exact dependency directory without fetching baseline implementations.
    root="$PWD/assets/runs/024"
    mkdir -p "$root"
    exec 8>"$root/setup.lock"
    flock -n 8 || { echo "Qwen setup already active"; exit 1; }
    deps="$root/deps-$(sha256sum "$prior/requirements.txt" | cut -c1-12)"
    if [[ ! -f "$deps/ready" ]]; then
        export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ PIP_CACHE_DIR="$base/pip-cache"
        unset PIP_EXTRA_INDEX_URL
        python -m pip install --no-deps --upgrade --target "$deps" -r "$prior/requirements.txt"
        touch "$deps/ready"
    fi
    python - <<'PY'
import fcntl, sys
sys.path.insert(0,"exp/024-qwen-ovo")
from assets024 import fetch_ovo, fetch_qwen, ovo
with (ovo.ASSETS/".prepare-001.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    fetch_ovo()
    fetch_qwen()
PY
    flock -u 8
    export PYTHONPATH="$deps"
    python -c 'import sys; sys.path.insert(0,"exp/026-qwen-single"); import backend026; print("026 single-image backend ready")'
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python "$exp/main026.py" "$action" "$revision"
