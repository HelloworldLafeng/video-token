#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/027-streamingbench
prior=exp/024-qwen-ovo
action=${1:-status}
if (( $# )); then shift; fi
if (( $# > 1 )) || { (( $# )) && [[ $1 != --exclude-332 ]]; }; then
    echo 'Only --exclude-332 is supported after the action' >&2
    exit 2
fi
case "$action" in
  prepare|verify|run|run-submit|report|submit|status) ;;
  *) echo "Usage: bash $exp/run.sh {prepare|verify|run|run-submit|report|submit|status}" >&2; exit 2 ;;
esac
base=${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "$base/envs/video-token"
export HF_ENDPOINT="$endpoint" HF_HOME="${HF_HOME:-$PWD/assets/.hf}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
unset PYTHONPATH LIMIT_VIDEOS METHODS FPS HF_TOKEN HUGGING_FACE_HUB_TOKEN MLVU_MIRROR_AUTH
# Keep 023's own code identity unchanged. No 027 outputs/docs enter the revision key.
files=("$exp"/*.py "$exp"/*.sh exp/0{01,06,07,08,09,10,11,12,13,14,23,24,26}-*/*.py
       exp/001-anchor-context/requirements.txt exp/007-ovo-baselines/upstream.json
       exp/011-fluxmem/upstream.json "$prior"/{requirements.txt,sources.json}
       scripts/mlvu/download.py scripts/setup-env.sh scripts/hf-endpoint)
git diff --quiet HEAD -- "${files[@]}" || { echo '027 code differs from HEAD'; exit 1; }
revision=$(git log -1 --format=%H -- "${files[@]}")
[[ -n $revision ]]
if [[ $action == prepare || $action == verify || $action == run || $action == run-submit ]]; then
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ PIP_CACHE_DIR="$base/pip-cache"
    unset PIP_EXTRA_INDEX_URL
    if ! python -c 'from importlib.metadata import version; assert version("logzero") == "1.7.0"' 2>/dev/null; then
        python -m pip install logzero==1.7.0
    fi
    root="$PWD/assets/runs/024"
    mkdir -p "$root"
    exec 8>"$root/setup.lock"
    flock -n 8 || { echo "Qwen setup already active"; exit 1; }
    export QWEN_DEPS="$root/deps-$(sha256sum "$prior/requirements.txt" | cut -c1-12)"
    if [[ ! -f "$QWEN_DEPS/ready" ]]; then
        python -m pip install --no-deps --upgrade --target "$QWEN_DEPS" -r "$prior/requirements.txt"
        touch "$QWEN_DEPS/ready"
    fi
    exec 8>&-
    python -c 'import transformers as t; assert t.__version__=="4.46.3"'
    PYTHONPATH="$QWEN_DEPS" python -c 'import transformers as t; assert t.__version__=="4.57.1"'
fi
exec python "$exp/main027.py" "$action" "$revision" "$@"
