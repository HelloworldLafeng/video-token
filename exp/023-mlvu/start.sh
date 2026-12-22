#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# > 1 )) || [[ ${1:-} != --release-a && ${1:-} != --keep-a ]]; then
    echo "Use --release-a for verified A cleanup before B, or --keep-a to run only A." >&2
    exit 2
fi
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}" MAX_GPUS="${MAX_GPUS:-4}"
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
tokenpath=${HF_TOKEN_PATH:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/token}
if [[ ${endpoint%/} == https://huggingface.co && -z ${HF_TOKEN:-} && ! -s $tokenpath ]]; then
    read -rsp '输入已获得 MLVU/MVLU 权限的 HF 只读令牌（不回显） ' HF_TOKEN
    echo
    [[ -n $HF_TOKEN ]] || exit 1
    export HF_TOKEN
fi
args=(batch-a)
if [[ $1 == --release-a ]]; then args=(run --release-a); fi
nohup bash -ec '
    trap "echo 023 stopped. Check 023.log and per-GPU logs." ERR
    echo "023 started $(date -u) $(git rev-parse HEAD)"
    bash exp/023-mlvu/run.sh "$@"
    echo "023 finished $(date -u)"
' bash "${args[@]}" >>023.log 2>&1 </dev/null &
echo "023 PID $! -> $PWD/023.log"
