#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}"
export MAX_GPUS="${MAX_GPUS:-4}" VERIFY_WORKERS="${VERIFY_WORKERS:-8}"
action=run-submit
if (( $# )) && [[ $1 != --exclude-332 ]]; then action=$1; shift; fi
if (( $# > 1 )) || { (( $# )) && [[ $1 != --exclude-332 ]]; }; then
    echo 'Usage: start.sh [prepare|verify|run|run-submit] [--exclude-332]' >&2
    exit 2
fi
case "$action" in
  prepare|verify|run|run-submit) ;;
  *) echo 'Expected prepare, verify, run or run-submit'; exit 2 ;;
esac
mkdir -p assets/runs/027
exec 7>assets/runs/027/start.lock
flock -n 7 || { echo '027 already running'; exit 1; }
nohup bash -ec '
    trap "echo 027 stopped. Check 027.log and the per-GPU logs." ERR
    echo "027 started $(date -u) $(git rev-parse HEAD) $*"
    bash scripts/setup-env.sh
    bash exp/027-streamingbench/run.sh "$@"
    echo "027 finished $(date -u)"
' bash "$action" "$@" >>027.log 2>&1 </dev/null &
echo "027 PID $! -> $PWD/027.log"
