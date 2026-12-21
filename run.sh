#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in smoke|quick|full|report) ;; *) echo 'Usage: bash run.sh smoke|quick|full|report [options]'; exit 2;; esac
export HF_HOME="${HF_HOME:-/workspace/hf}" VLLM_NO_USAGE_STATS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
# RunPod templates may enable hf_transfer outside our isolated environment.
export HF_HUB_ENABLE_HF_TRANSFER=0
export UV_CACHE_DIR=/workspace/.uv-cache UV_LINK_MODE=copy
if [[ "$1" != report ]]; then
  [[ $(uname -m) == x86_64 ]] || { echo 'Requires x86_64 Linux'; exit 1; }
  nvidia-smi
  df -h /workspace
  mkdir -p .tools
  export PATH="$PWD/.tools:$PATH"
  if ! command -v uv >/dev/null; then
    python3 -m pip install --target .tools/uvpkg uv==0.9.18
    ln -sf "$PWD/.tools/uvpkg/bin/uv" .tools/uv
  fi
  if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.11 .venv; fi
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip check --python .venv/bin/python
fi
source .venv/bin/activate
exec python bench.py "$@"
