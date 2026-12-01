#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tools
python3 -m pip install --upgrade --target .tools/python -r python/requirements.txt
if [[ "${1:-}" == cuda && ! -x .tools/cuda/bin/nvcc ]]; then
  curl --fail --silent --show-error --location https://micro.mamba.pm/api/micromamba/linux-64/2.5.0 |
    tar -xj -C .tools bin/micromamba
  export MAMBA_ROOT_PREFIX="$PWD/.tools/mamba"
  .tools/bin/micromamba create -y -p "$PWD/.tools/cuda" -c nvidia -c conda-forge \
    'cuda-nvcc=12.8.93' 'cuda-cudart-dev=12.8.90' 'libcublas-dev=12.8.5.5' 'cuda-sanitizer-api=12.8.93'
fi
