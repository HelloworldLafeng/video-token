#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/012-e-timing
base=exp/001-anchor-context
action=${1:-run}
case "$action" in
  prepare|devices|run|status|report|register|submit|run-submit) ;;
  *) echo "Usage: bash $exp/run.sh [prepare|devices|run|status|report|register|submit|run-submit]" >&2; exit 2 ;;
esac
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token"
export HF_ENDPOINT="$endpoint" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
files=("$exp/"{main012.py,plan012.py,backend012.py,execute012.py,results012.py,run.sh,start.sh}
       exp/011-fluxmem/results/ovo-rt-bt-full-fps0.5-fluxmem-ov-918d756b1b.json
       exp/010-temporal-cues/{design.py,cues.py}
       exp/010-temporal-cues/results/ovo-rt-bt-full-fps0.5-EFG-b80a4034b8.json
       exp/009-d-timing/{timing_run.py,schedule.py,worker.py,metrics.py,results/ovo-rt-bt-full-fps0.5-D-8bc6d6c56c.json}
       exp/008-readout-ablation/{study.py,readout.py,summary.py,results/ovo-rt-bt-full-fps0.5-BCD-e50072b56f.json}
       exp/007-ovo-baselines/{protocol.py,ours.py,adapters.py,stream.py,report.py,upstream.json,results/ovo-rt-bt-full-fps0.5-b776f49176.json}
       exp/006-budget-allocation/policies.py "$base/"{data.py,engine.py,selection.py,prepare.py,transfers.py,requirements.txt,download.sh} scripts/setup-env.sh)
git diff --exit-code HEAD -- "${files[@]}"
revision=$(git log -1 --format=%H -- "${files[@]}")
if [[ $action == run || $action == run-submit || $action == prepare ]]; then
  options=()
  if [[ -n ${LIMIT_VIDEOS:-} ]]; then
    [[ $action != run-submit && $LIMIT_VIDEOS =~ ^[1-9][0-9]{0,2}$ && $LIMIT_VIDEOS -le 512 ]] ||
      { echo "Invalid LIMIT_VIDEOS for $action"; exit 2; }
    options=(--limit-videos "$LIMIT_VIDEOS")
  fi
  if ! python "$base/data.py" ovo-bench "${options[@]}" ||
     [[ ! -s assets/models/llava-onevision-qwen2-7b-ov-hf/video_processor/preprocessor_config.json ]]; then
    bash "$base/download.sh" ovo-bench
  fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python "$exp/main012.py" "$action" "$revision"
