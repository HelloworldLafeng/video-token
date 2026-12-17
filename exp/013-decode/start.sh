#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LIMIT_VIDEOS
export GPU_IDS="${GPU_IDS:-5,6,7}" RUN_TAG="${RUN_TAG:-main}"
nohup bash -ec '
  echo "013 start $(date -u) $(git rev-parse HEAD) tag=$RUN_TAG"
  bash scripts/setup-env.sh
  bash exp/013-decode/run.sh run-submit
  echo "013 submitted $(date -u)"
' >>013.log 2>&1 </dev/null &
echo "013 PID $! -> $PWD/013.log"
