#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}" VERIFY_WORKERS="${VERIFY_WORKERS:-8}"
nohup bash -ec '
  trap "echo 025 stopped. Check 025.log and GPU logs." ERR
  echo "025 started $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  bash exp/025-epm-audit/run.sh run-submit
  echo "025 finished $(date -u)"
' >>025.log 2>&1 </dev/null &
echo "025 PID $! -> $PWD/025.log"
