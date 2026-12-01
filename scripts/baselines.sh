#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tools/tmp
export TMPDIR="$PWD/.tools/tmp"
export OPENBLAS_NUM_THREADS="${NANOINFER_JOBS:-2}"
export PYTHONPATH="$PWD/.tools/torch:$PWD/.tools/hf:$PWD/.tools/python${PYTHONPATH:+:$PYTHONPATH}"
out="${2:-results/local}"
tag=b12870
case "${1:-torch}" in
  setup-torch)
    python3 -m pip install --target .tools/torch 'torch==2.9.1+cu128' \
      --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
    python3 -m pip install --target .tools/hf 'transformers==5.4.0' 'tokenizers==0.22.2' \
      'huggingface-hub==1.33.0' 'safetensors==0.8.0'
    ;;
  torch)
    for model in tiny qwen; do
      python3 benchmarks/run.py "$model" --matrix torch --lengths 32 128 --output "$out/$model-torch"
    done
    ;;
  llama)
    if [[ ! -d .tools/llama/.git ]]; then
      git clone --branch "$tag" --depth 1 https://github.com/ggml-org/llama.cpp.git .tools/llama
    fi
    if [[ $(git -C .tools/llama rev-parse HEAD) != $(git -C .tools/llama rev-parse "$tag^{commit}") ]]; then
      echo "llama.cpp headers must match release $tag" >&2
      exit 1
    fi
    plugins="$PWD/.tools/llama-bin/llama-$tag"
    if [[ ! -f "$plugins/libllama.so" ]]; then
      mkdir -p .tools/llama-bin
      archive="llama-$tag-bin-ubuntu-cuda-12.8-x64.tar.gz"
      curl -fsSL --retry 2 "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$archive" \
        -o ".tools/llama-bin/$archive"
      tar -xzf ".tools/llama-bin/$archive" -C .tools/llama-bin
    fi
    export LD_LIBRARY_PATH="$plugins:$PWD/.tools/cuda/lib:$PWD/.tools/torch/nvidia/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PYTHONPATH="$PYTHONPATH:$PWD/.tools/llama/gguf-py"
    if [[ ! -s models/cache/qwen/model-f32.gguf ]]; then
      python3 .tools/llama/convert_hf_to_gguf.py models/cache/qwen --outtype f32 \
        --outfile models/cache/qwen/model-f32.gguf
    fi
    c++ -O3 -std=c++17 -I .tools/llama/include -I .tools/llama/ggml/include \
      benchmarks/llama_baseline.cpp "$plugins/libllama.so" "$plugins/libggml.so" "$plugins/libggml-base.so" \
      -o .tools/llama-bin/llama_baseline
    python3 benchmarks/run.py qwen --matrix llama --lengths 32 128 --output "$out/qwen-llama"
    ;;
  *)
    echo "usage: $0 [setup-torch|torch|llama] [output-directory]" >&2
    exit 2
    ;;
esac
