#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}"
nohup bash -ec '
  trap "echo 017 failed. Check 017.log and the per-GPU logs." ERR
  echo "017 start $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/017-keydiff-temporal/run.sh run-submit
  echo "017 submitted $(date -u)"
' >>017.log 2>&1 </dev/null &
echo "017 PID $! -> $PWD/017.log"
