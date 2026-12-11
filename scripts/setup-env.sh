#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
base=${VIDEO_TOKEN_CONDA_ROOT:-/workspace/conda}
prefix="$base/envs/video-token"
export CONDA_ENVS_PATH="$base/envs" CONDA_PKGS_DIRS="$base/pkgs"
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
export PIP_CACHE_DIR="$base/pip-cache" PYTHONNOUSERSITE=1
unset PIP_EXTRA_INDEX_URL PYTHONPATH
mkdir -p "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"
exec 9>"$base/setup.lock"
flock 9

channel=${ALI_CONDA_CHANNEL:-https://mirrors.aliyun.com/anaconda/pkgs/main}
if [[ ! -x "$prefix/bin/python" ]]; then
  if curl -fsIL --max-time 12 "$channel/linux-64/repodata.json" >/dev/null &&
     curl -fsIL --max-time 12 "$channel/noarch/repodata.json" >/dev/null; then
    if [[ -f "$prefix/conda-meta/history" ]]; then action=install; else action=create; fi
    /opt/conda/bin/conda "$action" -y -p "$prefix" --override-channels -c "$channel" python=3.11 pip
  else
    # The pinned installer includes Python and Conda packages for offline installation.
    file=Miniconda3-py311_24.9.2-0-Linux-x86_64.sh
    digest=62ef806265659c47e37e22e8f9adce29e75c4ea0497e619c280f54c823887c4f
    installer="$base/$file"
    echo "Aliyun Conda index unavailable; bootstrapping the prefix with a verified installer."
    if ! echo "$digest  $installer" | sha256sum -c --status; then
      curl -fL --retry 2 "https://mirrors.aliyun.com/anaconda/miniconda/$file" -o "$installer.part" ||
        curl -fL --retry 3 "https://repo.anaconda.com/miniconda/$file" -o "$installer.part"
      echo "$digest  $installer.part" | sha256sum -c -
      mv "$installer.part" "$installer"
    fi
    bash "$installer" -b -u -p "$prefix"
  fi
fi
"$prefix/bin/python" -c 'import sys; assert (3, 9) <= sys.version_info[:2] <= (3, 12), "This experiment needs Python 3.9–3.12"'
cat > "$prefix/.condarc" <<EOF
channels:
  - $channel
show_channel_urls: true
EOF
"$prefix/bin/python" -m pip config --site set global.index-url "$PIP_INDEX_URL"
"$prefix/bin/python" -m pip install -r exp/001-anchor-context/requirements.txt
/opt/conda/bin/conda env config vars set -p "$prefix" "HF_ENDPOINT=${HF_ENDPOINT:-$(<scripts/hf-endpoint)}"
echo "Ready: source /opt/conda/etc/profile.d/conda.sh && conda activate $prefix"
