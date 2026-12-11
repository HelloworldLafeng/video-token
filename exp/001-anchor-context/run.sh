#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
dataset=${1:-streamingbench}
case "$dataset" in streamingbench|ovo-bench) ;; *) echo "Unknown dataset: $dataset" >&2; exit 2;; esac
prefix=${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token
# Preserve an explicit caller override across Conda activation, including for older environments.
hub_endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "$prefix"
export HF_ENDPOINT="$hub_endpoint"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export HF_HOME="${HF_HOME:-$PWD/assets/.hf}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
limit=()
label=full
if [[ -n ${LIMIT_VIDEOS:-} ]]; then
  [[ $LIMIT_VIDEOS =~ ^[1-9][0-9]*$ ]] || { echo "Invalid LIMIT_VIDEOS" >&2; exit 2; }
  limit=(--limit-videos "$LIMIT_VIDEOS")
  label="first-$LIMIT_VIDEOS"
fi
revision=$(git log -1 --format=%H -- scripts/setup-env.sh 'exp/001-anchor-context/*.py' \
  exp/001-anchor-context/run.sh exp/001-anchor-context/requirements.txt)
out="$PWD/assets/runs/001/$dataset-$label-${revision:0:10}"
python "$here/prepare.py" "$dataset" "${limit[@]}"
IFS=',' read -ra devices <<< "${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}"
pids=()
for i in "${!devices[@]}"; do
  CUDA_VISIBLE_DEVICES="${devices[i]}" python "$here/evaluate.py" "$dataset" \
    "${limit[@]}" --output "$out" --revision "$revision" \
    --shards "${#devices[@]}" --shard-index "$i" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 )) || { echo "Worker failed; rerun the same command to resume." >&2; exit 1; }
python "$here/report.py" "$out"
