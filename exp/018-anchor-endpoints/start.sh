#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS METHODS FPS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}"
nohup bash -ec '
  trap "echo 018 failed. Check 018.log and the per-GPU logs." ERR
  echo "018 start $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/018-anchor-endpoints/run.sh run-submit
  echo "018 submitted $(date -u)"
' >>018.log 2>&1 </dev/null &
echo "018 PID $! -> $PWD/018.log"
