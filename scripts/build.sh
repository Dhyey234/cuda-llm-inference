#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.tools/python${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$PWD/.tools/python/bin:$PATH"
flags=()
if [[ ${1:-} == cpu ]]; then
  directory=build-cpu
  flags+=(-DNANOINFER_CUDA=OFF)
else
  directory=build
  flags+=(-DNANOINFER_CUDA=ON)
  if [[ -x .tools/cuda/bin/nvcc ]]; then
    export PATH="$PWD/.tools/cuda/bin:$PATH"
    flags+=("-DCMAKE_CUDA_COMPILER=$PWD/.tools/cuda/bin/nvcc"
            "-DCMAKE_CXX_COMPILER=$PWD/.tools/cuda/bin/x86_64-conda-linux-gnu-g++"
            "-DCMAKE_CUDA_HOST_COMPILER=$PWD/.tools/cuda/bin/x86_64-conda-linux-gnu-g++"
            "-DCUDAToolkit_ROOT=$PWD/.tools/cuda")
  fi
fi
cmake -S . -B "$directory" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON "${flags[@]}"
cmake --build "$directory" --parallel "${NANOINFER_JOBS:-2}"
