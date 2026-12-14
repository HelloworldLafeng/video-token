#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/006-budget-allocation
base=exp/001-anchor-context
action=${1:-run}
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token"
export HF_ENDPOINT="$endpoint"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/assets/.hf}"
unset PYTHONPATH
sources=(scripts/setup-env.sh "$base/"{data.py,engine.py,selection.py,requirements.txt}
         "$exp/"{run.sh,policies.py,protocol.py,worker.py,summary.py,profile_one.py,launch.py})
rev=$(git log -1 --format=%H -- "${sources[@]}")
git diff --exit-code "$rev" -- "${sources[@]}"
args=("$rev")
label=excl332
if [[ $action == profile ]]; then LIMIT_VIDEOS=${LIMIT_VIDEOS:-1}; fi
if [[ -n ${LIMIT_VIDEOS:-} ]]; then
  [[ $LIMIT_VIDEOS =~ ^[1-9][0-9]*$ && $LIMIT_VIDEOS -le 499 ]] || {
    echo "LIMIT_VIDEOS must be in 1..499" >&2; exit 2; }
  args+=(--limit "$LIMIT_VIDEOS")
  label="first-$LIMIT_VIDEOS"
fi
name="streamingbench-$label-${rev:0:10}"
out="assets/runs/006/$name"
case "$action" in
  status|report|register)
    exec python "$exp/summary.py" "$action" "${args[@]}" ;;
  submit)
    [[ $label == excl332 ]] || { echo "Unset LIMIT_VIDEOS before submission" >&2; exit 2; }
    files=(doc/assets.md doc/experiments.md "$exp/results/$name.json")
    python "$exp/summary.py" register "${args[@]}"
    git add -- "${files[@]}"
    git diff --cached --check -- "${files[@]}"
    git diff --cached --stat -- "${files[@]}"
    if ! git diff --cached --quiet -- "${files[@]}"; then
      git commit --only -m "登记实验 006 帧间预算分配的配对结果（499 个视频）" -- "${files[@]}"
    fi
    git push origin HEAD
    git log -1 --oneline
    exit 0 ;;
  run|profile) ;;
  *) echo "Usage: bash $exp/run.sh [run|status|report|register|submit|profile]" >&2; exit 2 ;;
esac

check=("$exp/protocol.py")
count=
if [[ -n ${LIMIT_VIDEOS:-} ]]; then
  count=$LIMIT_VIDEOS
  if (( count >= 332 )); then count=$((count + 1)); fi
  check+=("$LIMIT_VIDEOS")
fi
if ! python "${check[@]}"; then
  unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
  LIMIT_VIDEOS=${count:-} bash "$base/download.sh" streamingbench
  python "${check[@]}"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ $action == profile ]]; then
  exec python -u "$exp/launch.py" "${args[@]}" --profile
fi
python "$exp/summary.py" init "${args[@]}"
echo "Run $name -> $out"
python -u "$exp/launch.py" "${args[@]}"
python "$exp/summary.py" report "${args[@]}"
