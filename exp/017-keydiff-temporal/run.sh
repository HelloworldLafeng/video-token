#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/017-keydiff-temporal
ref=exp/016-keydiff-coverage
base=exp/001-anchor-context
prev=exp/002-position-history
action=${1:-run}
case "$action" in
  prepare|devices|run|run-submit|status|report|register|submit) ;;
  *) echo "Usage: bash $exp/run.sh [prepare|devices|run|run-submit|status|report|register|submit]" >&2; exit 2 ;;
esac
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token"
export HF_ENDPOINT="$endpoint" HF_HOME="${HF_HOME:-$PWD/assets/.hf}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
files=("$exp/"{plan017.py,selector017.py,trace017.py,worker017.py,launch017.py,analysis017.py,main017.py,run.sh,start.sh}
       "$ref/"{plan016.py,selection016.py,worker016.py,launch016.py}
       "$ref/results/streamingbench-excl332-keydiff-464647023a"{.json,-videos.npz}
       exp/006-budget-allocation/policies.py
       "$prev/"{protocol.py,policies.py,results/streamingbench-excl332-8eaaad5753.json}
       "$base/"{data.py,engine.py,selection.py,prepare.py,transfers.py,requirements.txt,download.sh}
       scripts/setup-env.sh scripts/hf-endpoint)
git diff --exit-code HEAD -- "${files[@]}"
revision=$(git log -1 --format=%H -- "${files[@]}")
if [[ $action == prepare || $action == run || $action == run-submit ]]; then
  count=
  check=("$prev/protocol.py")
  if [[ -n ${LIMIT_VIDEOS:-} ]]; then
    [[ $action != run-submit && $LIMIT_VIDEOS =~ ^[1-9][0-9]{0,2}$ && $LIMIT_VIDEOS -le 499 ]] ||
      { echo "Invalid LIMIT_VIDEOS for $action"; exit 2; }
    count=$LIMIT_VIDEOS
    if (( count >= 332 )); then count=$((count+1)); fi
    check+=("$LIMIT_VIDEOS")
  fi
  if ! python "${check[@]}"; then
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    LIMIT_VIDEOS="$count" bash "$base/download.sh" streamingbench
    python "${check[@]}"
  fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python "$exp/main017.py" "$action" "$revision"
