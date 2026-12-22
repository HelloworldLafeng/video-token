#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/020-recent3
base=exp/001-anchor-context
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH LIMIT_VIDEOS METHODS FPS
files=("$exp/"{main020.py,plan020.py,execute020.py,report020.py,run.sh,start.sh}
       exp/019-visual-budget/{plan019.py,execute019.py,results/ovo-rt-bt-full-fps0.5-auto8-budget-91c03aaee6.json}
       exp/018-anchor-endpoints/{plan018.py,report018.py}
       exp/015-anchor-ratio/{plan015.py,report015.py}
       exp/014-auto8/{plan014.py,execute014.py,verify014.py,report014.py,results/ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010.json}
       exp/013-decode/{plan013.py,decode013.py}
       exp/012-e-timing/{plan012.py,backend012.py,results012.py,results/ovo-rt-bt-full-fps0.5-E-858dd063d2.json}
       exp/011-fluxmem/{plan011.py,upstream.py,upstream.json,results/ovo-rt-bt-full-fps0.5-fluxmem-ov-918d756b1b.json}
       exp/010-temporal-cues/{design.py,cues.py,results/ovo-rt-bt-full-fps0.5-EFG-b80a4034b8.json}
       exp/009-d-timing/{timing_run.py,schedule.py,worker.py,metrics.py,results/ovo-rt-bt-full-fps0.5-D-8bc6d6c56c.json}
       exp/008-readout-ablation/{study.py,readout.py,summary.py,results/ovo-rt-bt-full-fps0.5-BCD-e50072b56f.json}
       exp/007-ovo-baselines/{protocol.py,ours.py,adapters.py,stream.py,report.py,upstream.json,results/ovo-rt-bt-full-fps0.5-b776f49176.json}
       exp/006-budget-allocation/policies.py "$base/"{data.py,engine.py,selection.py,prepare.py,transfers.py,requirements.txt,download.sh}
       scripts/setup-env.sh scripts/hf-endpoint)
git diff --exit-code HEAD -- "${files[@]}"
revision=$(git log -1 --format=%H -- "${files[@]}")
if [[ $action == prepare || $action == run || $action == run-submit ]]; then
  if ! python "$base/data.py" ovo-bench ||
     [[ ! -s assets/models/llava-onevision-qwen2-7b-ov-hf/video_processor/preprocessor_config.json ]]; then
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    bash "$base/download.sh" ovo-bench
    python "$base/data.py" ovo-bench
  fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python "$exp/main020.py" "$action" "$revision"
