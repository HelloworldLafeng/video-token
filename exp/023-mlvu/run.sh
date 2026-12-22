#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=exp/023-mlvu
action=${1:-status}
if (( $# )); then shift; fi
case "$action" in
    run|batch-a|prepare|status|report|release-a|release-b) ;;
    *) echo "Unknown 023 action" >&2; exit 2 ;;
esac
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
prefix=${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token
if [[ ! -x $prefix/bin/python ]]; then
    bash scripts/setup-env.sh
fi
source /opt/conda/etc/profile.d/conda.sh
conda activate "$prefix"
export HF_ENDPOINT="$endpoint" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH LIMIT_VIDEOS METHODS FPS
if [[ $action == run || $action == batch-a || $action == prepare ]]; then
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    if [[ ${endpoint%/} == https://huggingface.co ]] && [[ -t 0 ]]; then
        if ! python -c 'from huggingface_hub import get_token; raise SystemExit(not get_token())'; then
            read -rsp '输入已获得 MLVU/MVLU 权限的 HF 只读令牌（不回显） ' HF_TOKEN
            echo
            [[ -n $HF_TOKEN ]] || exit 1
            export HF_TOKEN
        fi
    fi
fi
# Result and registration commits must not change the checkpoint namespace.
files=("$exp"/*.py "$exp"/*.sh scripts/mlvu/download.py scripts/setup-env.sh scripts/hf-endpoint
       exp/0{01,06,07,08,09,10,11,12,13,14}-*/*.py exp/001-anchor-context/requirements.txt
       exp/007-ovo-baselines/upstream.json exp/011-fluxmem/upstream.json)
git diff --quiet HEAD -- "${files[@]}" || { echo "Uncommitted code change"; exit 1; }
revision=$(git log -1 --format=%H -- "${files[@]}")
exec python "$exp/main023.py" "$action" "$revision" "$@"
