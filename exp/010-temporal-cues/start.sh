#!/usr/bin/env bash
# The caller has just cloned or fast-forwarded this checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}" IDLE_COPIES="${IDLE_COPIES:-2}"
nohup bash -ec '
  echo "010 start $(date -u) $(git rev-parse HEAD)"
  bash scripts/setup-env.sh
  source /opt/conda/etc/profile.d/conda.sh
  conda activate "${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token"
  bash exp/010-temporal-cues/run.sh run
  bash exp/010-temporal-cues/run.sh submit
  echo "010 submitted $(date -u)"
' >>010.log 2>&1 </dev/null &
echo "010 PID $! -> $PWD/010.log"
