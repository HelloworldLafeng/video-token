#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}" VERIFY_WORKERS="${VERIFY_WORKERS:-8}"
action=${1:-run-submit}
case "$action" in
    pilot|run-submit) ;;
    *) echo 'Expected pilot or run-submit'; exit 2 ;;
esac
nohup bash -ec '
  trap "echo 024 stopped. Check 024.log and GPU logs." ERR
  echo "024 started $(date -u) $(git rev-parse HEAD) $1"
  bash scripts/setup-env.sh
  bash exp/024-qwen-ovo/run.sh "$1"
  echo "024 finished $(date -u)"
' bash "$action" >>024.log 2>&1 </dev/null &
echo "024 PID $! -> $PWD/024.log"
