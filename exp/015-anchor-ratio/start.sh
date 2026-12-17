#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS METHODS FPS
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}"
nohup bash exp/015-anchor-ratio/queue.sh >>015.log 2>&1 </dev/null &
echo "Queue PID $! -> $PWD/015.log (014 output in $PWD/014.log)"
