#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/014-auto8
base=exp/001-anchor-context
action=${1:-run}
case "$action" in
  prepare|devices|verify|run|status|report|register|submit|run-submit) ;;
  *) echo "Usage: bash $exp/run.sh [prepare|devices|verify|run|status|report|register|submit|run-submit]" >&2; exit 2 ;;
esac
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token"
export HF_ENDPOINT="$endpoint" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
unset LIMIT_VIDEOS METHODS FPS
files=("$exp/"{main014.py,plan014.py,execute014.py,verify014.py,report014.py,run.sh,start.sh}
       exp/013-decode/{plan013.py,decode013.py}
       exp/012-e-timing/{plan012.py,backend012.py,results012.py,results/ovo-rt-bt-full-fps0.5-E-858dd063d2.json}
       exp/011-fluxmem/{plan011.py,upstream.py,upstream.json,backend011.py,memory011.py}
       exp/011-fluxmem/results/ovo-rt-bt-full-fps0.5-fluxmem-ov-918d756b1b.json
       exp/010-temporal-cues/{design.py,cues.py}
       exp/010-temporal-cues/results/ovo-rt-bt-full-fps0.5-EFG-b80a4034b8.json
       exp/009-d-timing/{timing_run.py,schedule.py,worker.py,metrics.py,results/ovo-rt-bt-full-fps0.5-D-8bc6d6c56c.json}
       exp/008-readout-ablation/{study.py,readout.py,summary.py,results/ovo-rt-bt-full-fps0.5-BCD-e50072b56f.json}
       exp/007-ovo-baselines/{protocol.py,ours.py,adapters.py,stream.py,report.py,upstream.json,results/ovo-rt-bt-full-fps0.5-b776f49176.json}
       exp/006-budget-allocation/policies.py "$base/"{data.py,engine.py,selection.py,prepare.py,transfers.py,requirements.txt,download.sh} scripts/setup-env.sh)
git diff --exit-code HEAD -- "${files[@]}"
revision=$(git log -1 --format=%H -- "${files[@]}")
if [[ $action == prepare || $action == verify || $action == run || $action == run-submit ]]; then
  if ! python "$base/data.py" ovo-bench ||
     [[ ! -s assets/models/llava-onevision-qwen2-7b-ov-hf/video_processor/preprocessor_config.json ]]; then
    bash "$base/download.sh" ovo-bench
  fi
  if [[ $action != verify ]] &&
     ! python -c 'from importlib.metadata import version; assert version("logzero") == "1.7.0"' 2>/dev/null; then
    PIP_CACHE_DIR="${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/pip-cache" python -m pip install \
      --index-url https://mirrors.aliyun.com/pypi/simple/ logzero==1.7.0
  fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python "$exp/main014.py" "$action" "$revision"
