#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/025-epm-audit
action=${1:-status}
case "$action" in
  run|run-submit|report|submit|status) ;;
  *) echo "Usage: bash $exp/run.sh {run|run-submit|report|submit|status}" >&2; exit 2 ;;
esac
base=${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "$base/envs/video-token"
export HF_ENDPOINT="$endpoint" HF_HOME="${HF_HOME:-$PWD/assets/.hf}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH LIMIT_VIDEOS METHODS FPS HF_TOKEN HUGGING_FACE_HUB_TOKEN
files=("$exp"/*.py "$exp"/*.sh exp/024-qwen-ovo/*.py exp/024-qwen-ovo/{sources.json,requirements.txt,run.sh}
       exp/024-qwen-ovo/results/*.json exp/0{01,06,07,08,09,10,11,12,13,14}-*/*.py
       exp/0{07,08,09,10,11,12,14}-*/results/*.json exp/001-anchor-context/requirements.txt
       exp/007-ovo-baselines/upstream.json exp/011-fluxmem/upstream.json
       scripts/mlvu/download.py scripts/setup-env.sh scripts/hf-endpoint)
git diff --quiet HEAD -- "${files[@]}" || { echo 'Uncommitted changes to 025 code'; exit 1; }
revision=$(git log -1 --format=%H -- "${files[@]}")
if [[ $action == run || $action == run-submit ]]; then
    # Pinned loader + model hash verification only. Does not run 024 measurements.
    bash exp/024-qwen-ovo/run.sh prepare
    export PYTHONPATH="$PWD/assets/runs/024/deps-$(sha256sum exp/024-qwen-ovo/requirements.txt | cut -c1-12)"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python "$exp/main025.py" "$action" "$revision"
