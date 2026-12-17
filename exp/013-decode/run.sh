#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/013-decode
action=${1:-run}
case "$action" in
  prepare|run|run-submit|status|report|register|submit) ;;
  *) echo "Usage: bash $exp/run.sh [prepare|run|run-submit|status|report|register|submit]" >&2; exit 2 ;;
esac
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token"
export HF_ENDPOINT="$endpoint" HF_HOME="${HF_HOME:-$PWD/assets/.hf}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PIP_CACHE_DIR="${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/pip-cache"
unset PYTHONPATH
files=("$exp/"{main.py,plan013.py,decode013.py,bench013.py,report013.py,run.sh,start.sh}
       exp/012-e-timing/results/ovo-rt-bt-full-fps0.5-E-858dd063d2.json
       exp/007-ovo-baselines/{protocol.py,stream.py,upstream.json}
       exp/001-anchor-context/{data.py,prepare.py,transfers.py,requirements.txt}
       scripts/setup-env.sh)
git diff --exit-code HEAD -- "${files[@]}"
revision=$(git log -1 --format=%H -- "${files[@]}")
exec python "$exp/main.py" "$action" "$revision"
