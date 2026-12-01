#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.tools/python${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${NANOINFER_JOBS:-2}"
out=${1:-results/local}
mkdir -p "$out"
runs=(--warmup "${NANOINFER_BENCH_WARMUP:-2}" --repeats "${NANOINFER_BENCH_REPEATS:-7}")
build/nanoinfer_kernels > "$out/kernels.csv"
python3 benchmarks/run.py tiny --matrix tiny --lengths 32 128 "${runs[@]}" --output "$out/tiny"
python3 benchmarks/run.py qwen --matrix precision --selection device --lengths 32 128 "${runs[@]}" --output "$out/qwen"
python3 benchmarks/run.py qwen --matrix contexts --selection device --lengths 32 128 512 1024 "${runs[@]}" --output "$out/contexts"
python3 benchmarks/run.py qwen --matrix quant-vector --selection device --lengths 32 128 "${runs[@]}" --output "$out/qwen-vector"
python3 benchmarks/run.py qwen --matrix f32 --lengths 32 128 "${runs[@]}" --output "$out/qwen-host"
python3 benchmarks/run.py qwen --matrix cpu --lengths 32 "${runs[@]}" --output "$out/qwen-cpu"
