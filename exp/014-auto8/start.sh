#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS METHODS FPS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}"
nohup bash -ec '
  trap "echo 014 failed. Check 014.log and the run directory." ERR
  echo "014 start $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/014-auto8/run.sh run-submit
  echo "014 submitted $(date -u)"
' >>014.log 2>&1 </dev/null &
echo "014 PID $! -> $PWD/014.log"
