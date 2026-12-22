#!/usr/bin/env bash
# Sourced by the MLVU launchers. Only strip paste delimiters at the edges.
read_mlvu_token() {
    local input start=$'\033[200~' end=$'\033[201~' pass
    if [[ ${MLVU_SHOW_TOKEN:-0} == 1 ]]; then
        IFS= read -er -p "$2（明文显示） " input || return 1
    else
        IFS= read -rs -p "$2（不回显） " input || return 1
        echo >&2
    fi
    # Some terminals show ESC as ^[. Also accept the literal notation if copied.
    for pass in outer inner; do
        input=${input#"${input%%[![:space:]]*}"}
        input=${input%"${input##*[![:space:]]}"}
        if [[ $pass == outer ]]; then
            input=${input#"$start"}
            input=${input%"$end"}
            input=${input#'^[[200~'}
            input=${input%'^[[201~'}
        fi
    done
    if [[ ! $input =~ ^hf_[A-Za-z0-9_-]+$ ]]; then
        echo '令牌格式不正确，请只粘贴以 hf_ 开头的完整令牌。未启动。' >&2
        return 2
    fi
    printf -v "$1" '%s' "$input"
}
