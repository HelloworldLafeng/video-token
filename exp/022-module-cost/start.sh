#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS METHODS FPS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}"
nohup bash -ec '
  trap "echo 022 failed. Check 022.log and the per-GPU logs." ERR
  echo "022 start $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/022-module-cost/run.sh run-submit
  echo "022 submitted $(date -u)"
' >>022.log 2>&1 </dev/null &
echo "022 PID $! -> $PWD/022.log"
