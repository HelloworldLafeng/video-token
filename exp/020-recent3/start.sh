#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS METHODS FPS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}"
nohup bash -ec '
  trap "echo 020 failed. Check 020.log and the per-GPU logs." ERR
  echo "020 start $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/020-recent3/run.sh run-submit
  echo "020 submitted $(date -u)"
' >>020.log 2>&1 </dev/null &
echo "020 PID $! -> $PWD/020.log"
