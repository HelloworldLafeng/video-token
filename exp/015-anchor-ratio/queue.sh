#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
trap 'echo "015 queue stopped at line $LINENO. Check 014.log and 015.log."' ERR
name=ovo-rt-bt-full-fps0.5-auto8-2d0b7bb010
root="assets/runs/014/$name"
result="exp/014-auto8/results/$name.json"
mkdir -p "$root" assets/runs/015
exec 7>assets/runs/015/.queue.lock
flock -n 7 || { echo "An overnight queue is already active"; exit 1; }
echo "015 queue start $(date -u) $(git rev-parse HEAD)"

# 014 holds this lock through result registration. Never hold it when starting 014 ourselves.
wait_for_014() {
  exec 8>>"$root/.launch.lock"
  if ! flock -n 8; then
    echo "014 already running, waiting for it to finish"
    flock 8
  fi
  flock -u 8
  exec 8>&-
}
has_014() {
  [[ -s "$result" ]] && git cat-file -e "HEAD:$result" 2>/dev/null
}

wait_for_014
if ! has_014; then
  echo "Preparing the shared environment"
  bash scripts/setup-env.sh
  wait_for_014
  if ! has_014; then
    echo "Starting or resuming 014. See 014.log"
    echo "014 start $(date -u) $(git rev-parse HEAD)" >>014.log
    if bash exp/014-auto8/run.sh run-submit >>014.log 2>&1; then
      echo "014 submitted $(date -u)" >>014.log
    else
      # A manually launched job could have taken the lock just as setup ended.
      wait_for_014
      has_014 || { echo "014 did not finish. Inspect 014.log before retrying."; exit 1; }
    fi
  fi
fi
has_014 || { echo "014 result missing. 015 will not start."; exit 1; }
echo "014 ready. Starting 015 $(date -u)"
bash exp/015-anchor-ratio/run.sh run-submit
echo "015 submitted $(date -u)"
