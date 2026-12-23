#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}" VERIFY_WORKERS="${VERIFY_WORKERS:-8}"
nohup bash -ec '
  trap "echo 026 stopped. Check 026.log and per-GPU logs." ERR
  echo "026 started $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/026-qwen-single/run.sh run-submit
  echo "026 finished $(date -u)"
' >>026.log 2>&1 </dev/null &
echo "026 PID $! -> $PWD/026.log"
