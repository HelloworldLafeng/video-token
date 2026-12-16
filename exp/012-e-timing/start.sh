#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
nohup bash -ec '
  echo "012 start $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/012-e-timing/run.sh run-submit
  echo "012 submitted $(date -u)"
' >>012.log 2>&1 </dev/null &
echo "012 PID $! -> $PWD/012.log"
