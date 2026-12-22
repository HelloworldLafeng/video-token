#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# < 2 )) || [[ $1 != plan && $1 != start ]]; then
    echo "用法  bash scripts/mlvu/run.sh {plan|start} {batch-a|batch-b|mc|all|2,4,5} [--mib-s 8] [--reserve-gib 40]" >&2
    exit 2
fi
mode=$1
shift
endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
prefix=${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token
if [[ ! -x "$prefix/bin/python" ]]; then
    echo "请先执行 bash scripts/setup-env.sh 配置共用环境。" >&2
    exit 1
fi
if [[ ${CONDA_PREFIX:-} != "$prefix" ]]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "$prefix"
fi
export HF_ENDPOINT="$endpoint" PYTHONNOUSERSITE=1
unset PYTHONPATH
cmd=("$prefix/bin/python" -B -u scripts/mlvu/download.py)
if [[ $mode == plan ]]; then
    exec "${cmd[@]}" plan "$@"
fi

# Keep the token out of command arguments, shell history and log files.
if [[ ${endpoint%/} == https://huggingface.co ]]; then
    if ! "$prefix/bin/python" -c 'from huggingface_hub import get_token; raise SystemExit(not get_token())'; then
        read -rsp '请输入已获 MLVU/MVLU 访问权的 HF 只读令牌（输入不回显） ' HF_TOKEN
        echo
        [[ -n $HF_TOKEN ]] || exit 1
        export HF_TOKEN
    fi
fi
root=${MLVU_ROOT:-assets/datasets/mlvu}
mkdir -p "$root"
log="$root/download.log"
priority=(nice -n 15)
if command -v ionice >/dev/null 2>&1; then
    priority+=(ionice -t -c 3)
fi
nohup "${priority[@]}" "${cmd[@]}" fetch "$@" >>"$log" 2>&1 </dev/null &
echo "后台 PID $!，请查看启动检查及完成状态"
printf 'tail -n 20 -f %q\n' "$log"
