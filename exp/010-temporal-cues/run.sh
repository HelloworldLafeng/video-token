#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/010-temporal-cues
old=exp/009-d-timing
prev=exp/007-ovo-baselines
study=exp/008-readout-ablation
base=exp/001-anchor-context
action=${1:-run}
case "$action" in
  prepare|devices|run|status|report|register|submit) ;;
  *) echo "Usage: bash $exp/run.sh [prepare|devices|run|status|report|register|submit]" >&2; exit 2 ;;
esac

endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token"
export HF_ENDPOINT="$endpoint" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
files=("$exp/"{main.py,design.py,cues.py,cue_model.py,dispatch.py,execute.py,analysis010.py,run.sh}
       "$old/"{timing_run.py,schedule.py,worker.py} "$old/results/ovo-rt-bt-full-fps0.5-D-8bc6d6c56c.json"
       "$study/"{study.py,readout.py} "$study/results/ovo-rt-bt-full-fps0.5-BCD-e50072b56f.json"
       "$prev/"{protocol.py,stream.py,adapters.py,ours.py,report.py,upstream.json}
       "$prev/results/ovo-rt-bt-full-fps0.5-b776f49176.json"
       "$base/"{data.py,engine.py,selection.py,prepare.py,transfers.py,requirements.txt,download.sh}
       "exp/006-budget-allocation/policies.py" scripts/setup-env.sh)
git diff --exit-code HEAD -- "${files[@]}"
revision=$(git log -1 --format=%H -- "${files[@]}")
if [[ $action == run || $action == prepare ]]; then
  options=()
  if [[ -n ${LIMIT_VIDEOS:-} ]]; then
    [[ $LIMIT_VIDEOS =~ ^[1-9][0-9]{0,2}$ && $LIMIT_VIDEOS -le 512 ]] || { echo "Invalid LIMIT_VIDEOS"; exit 2; }
    options=(--limit-videos "$LIMIT_VIDEOS")
  fi
  if ! python "$base/data.py" ovo-bench "${options[@]}" ||
     [[ ! -s assets/models/llava-onevision-qwen2-7b-ov-hf/video_processor/preprocessor_config.json ]]; then
    bash "$base/download.sh" ovo-bench
  fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python "$exp/main.py" "$action" "$revision"
