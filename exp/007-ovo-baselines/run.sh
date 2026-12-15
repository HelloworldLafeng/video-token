#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/007-ovo-baselines
action=${1:-run}
case "$action" in
  prepare|run|status|report|register|submit) ;;
  *) echo "Usage: bash $exp/run.sh [prepare|run|status|report|register|submit]" >&2; exit 2 ;;
esac

base=${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "$base/envs/video-token"
export HF_ENDPOINT="$endpoint" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
files=("$exp/*.py" "$exp/run.sh" "$exp/upstream.json" "exp/001-anchor-context/data.py"
       "exp/006-budget-allocation/policies.py" "exp/001-anchor-context/engine.py" "exp/001-anchor-context/selection.py"
       "exp/001-anchor-context/prepare.py" "exp/001-anchor-context/transfers.py" "exp/001-anchor-context/requirements.txt"
       "exp/001-anchor-context/download.sh" "scripts/setup-env.sh")
git diff --exit-code HEAD -- "${files[@]}"
revision=$(git log -1 --format=%H -- "${files[@]}")
if [[ $action == prepare || $action == run ]]; then
  [[ ${FPS:-0.5} =~ ^(0\.5|[12](\.0+)?)$ ]] || { echo "Invalid FPS"; exit 2; }
  options=()
  if [[ -n ${LIMIT_VIDEOS:-} ]]; then
    [[ $LIMIT_VIDEOS =~ ^[1-9][0-9]{0,2}$ && $LIMIT_VIDEOS -le 512 ]] || { echo "Invalid LIMIT_VIDEOS"; exit 2; }
    options=(--limit-videos "$LIMIT_VIDEOS")
  fi
  if [[ ${METHODS:-rekv} =~ (rekv|hermes|mukv) ]] && ! python -c 'from importlib.metadata import version; assert version("logzero") == "1.7.0"' 2>/dev/null; then
    PIP_CACHE_DIR="$base/pip-cache" python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple/ logzero==1.7.0
  fi
  if ! python exp/001-anchor-context/data.py ovo-bench "${options[@]}" || [[ ! -s assets/models/llava-onevision-qwen2-7b-ov-hf/video_processor/preprocessor_config.json ]]; then
    bash exp/001-anchor-context/download.sh ovo-bench
  fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python "$exp/evaluate.py" "$action" "$revision"
