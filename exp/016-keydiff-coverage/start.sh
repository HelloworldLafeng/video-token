#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}"
nohup bash -ec '
  trap "echo 016 failed. Check 016.log and the per-GPU logs." ERR
  echo "016 start $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/016-keydiff-coverage/run.sh run-submit
  echo "016 submitted $(date -u)"
' >>016.log 2>&1 </dev/null &
echo "016 PID $! -> $PWD/016.log"
