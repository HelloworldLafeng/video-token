#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
nohup bash -ec '
  echo "011 start $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/011-fluxmem/run.sh run-submit
  echo "011 submitted $(date -u)"
' >>011.log 2>&1 </dev/null &
echo "011 PID $! -> $PWD/011.log"
