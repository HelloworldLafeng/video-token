#!/usr/bin/env bash
set +x
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# > 2 )) || [[ ${1:-} != --release-a && ${1:-} != --keep-a ]] ||
   [[ $# == 2 && $2 != --mirror-token ]]; then
    echo "Usage: start.sh {--release-a|--keep-a} [--mirror-token]" >&2
    exit 2
fi
export GPU_IDS="${GPU_IDS:-5,6,7}" EXTRA_GPU_IDS="${EXTRA_GPU_IDS-0,1,2,3,4}" MAX_GPUS="${MAX_GPUS:-4}"
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
unset MLVU_MIRROR_AUTH mirror_secret
if [[ ${2:-} == --mirror-token ]]; then
    if [[ ${endpoint%/} != https://hf-mirror.com ]]; then
        echo "--mirror-token requires HF_ENDPOINT=https://hf-mirror.com" >&2
        exit 2
    fi
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
    echo "此模式会把本次输入的令牌发送给第三方 hf-mirror.com 读取 MLVU/MVLU。"
    echo "请仅使用为该数据集单独创建的细粒度只读令牌。不接受请按 Ctrl+C。"
    read -rsp '专用令牌（不回显） ' mirror_secret
    echo
    [[ $mirror_secret =~ ^hf_[A-Za-z0-9_-]+$ ]] || { echo '令牌格式不正确，未启动。' >&2; exit 2; }
    # A short here-string on FD 3 survives nohup. Do not export the token to child processes.
    exec 3<<<"$mirror_secret"
    unset mirror_secret
    export MLVU_MIRROR_AUTH=fd3
fi
export HF_ENDPOINT="$endpoint"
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
