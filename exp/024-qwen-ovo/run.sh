#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/024-qwen-ovo
action=${1:-status}
case "$action" in
  prepare|pilot|run|run-submit|status|report|submit) ;;
  *) echo "Usage: bash $exp/run.sh {prepare|pilot|run|run-submit|status|report|submit}" >&2; exit 2 ;;
esac
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
base=${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}
conda activate "$base/envs/video-token"
export HF_ENDPOINT="$endpoint" HF_HOME="${HF_HOME:-$PWD/assets/.hf}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
unset PYTHONPATH LIMIT_VIDEOS METHODS FPS HF_TOKEN HUGGING_FACE_HUB_TOKEN
files=("$exp"/*.py "$exp"/*.sh "$exp/sources.json" "$exp/requirements.txt"
       exp/0{01,06,07,08,09,10,11,12,13,14}-*/*.py
       exp/0{07,08,09,10,11,12,14}-*/results/*.json exp/001-anchor-context/requirements.txt
       exp/007-ovo-baselines/upstream.json exp/011-fluxmem/upstream.json
       scripts/mlvu/download.py scripts/setup-env.sh scripts/hf-endpoint)
git diff --quiet HEAD -- "${files[@]}" || { echo "024 code differs from HEAD"; exit 1; }
revision=$(git log -1 --format=%H -- "${files[@]}")
if [[ $action == prepare || $action == pilot || $action == run || $action == run-submit ]]; then
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    # Use the base Hub client for pinned data, and isolate all newer packages under 024.
    root="$PWD/assets/runs/024"
    mkdir -p "$root"
    exec 8>"$root/setup.lock"
    flock -n 8 || { echo "024 is already active"; exit 1; }
    deps="$root/deps-$(sha256sum "$exp/requirements.txt" | cut -c1-12)"
    if [[ ! -f "$deps/ready" ]]; then
        export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ PIP_CACHE_DIR="$base/pip-cache"
        unset PIP_EXTRA_INDEX_URL
        python -m pip install --no-deps --upgrade --target "$deps" -r "$exp/requirements.txt"
        touch "$deps/ready"
    fi
    python "$exp/assets024.py"
    export PYTHONPATH="$deps"
    python -c 'import sys; sys.path.insert(0,"exp/024-qwen-ovo"); import backend024, assets024, plan024; assets024.load_hermes(); plan024.upstream.load_class(); print("024 dependencies ready")'
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python "$exp/main024.py" "$action" "$revision"
