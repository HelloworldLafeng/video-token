#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
dataset=${1:-streamingbench}
hub_endpoint=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}
source /opt/conda/etc/profile.d/conda.sh
conda activate "${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}/envs/video-token"
export HF_ENDPOINT="$hub_endpoint" HF_HOME="${HF_HOME:-$PWD/assets/.hf}"
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_VERBOSITY="${HF_HUB_VERBOSITY:-info}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}" HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-90}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH
limit=()
if [[ -n ${LIMIT_VIDEOS:-} ]]; then
  [[ $LIMIT_VIDEOS =~ ^[1-9][0-9]*$ ]] || { echo "Invalid LIMIT_VIDEOS" >&2; exit 2; }
  limit=(--limit-videos "$LIMIT_VIDEOS")
fi
exec python "$here/prepare.py" "$dataset" "${limit[@]}"
