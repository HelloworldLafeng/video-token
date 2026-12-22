#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/mlvu/read-token.sh
for MLVU_SHOW_TOKEN in 0 1; do
    for paste in 'hf_demo' $'\e[200~hf_demo\e[201~' $'\e[200~hf_demo' \
                 '^[[200~hf_demo^[[201~' '^[[200~hf_demo' $' \e[200~ hf_demo \e[201~\r'; do
        unset result
        read_mlvu_token result 'test' <<<"$paste" 2>/dev/null
        [[ $result == hf_demo ]]
    done
    for paste in '' 'hf_demo hf_other' $'hf_de\e[200~mo' 'wrong'; do
        if read_mlvu_token result 'test' <<<"$paste" 2>/dev/null; then
            exit 1
        fi
    done
done
echo 'MLVU token input tests passed'
