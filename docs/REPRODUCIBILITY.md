# Reproducibility

Run from the repository root. Start with the [native CPU quick start](../README.md#quick-start-on-cpu). It builds and tests C++ primitives independently of CUDA, model weights and Python packages. Activate the pinned Python environment before model preparation or archive checks. A full `scripts/test.sh cpu` needs both prepared models. The CUDA archive can be checked offline with `python3 benchmarks/verify_exports.py --repeat results/restart`. The CUDA setup below and PyTorch/llama.cpp comparisons are optional. The model fetcher verifies the published artifact bytes against the included manifest before conversion. The inference executor needs no network after conversion.

```bash
scripts/setup.sh cuda
scripts/build.sh
export PYTHONPATH="$PWD/.tools/python"
python3 python/prepare.py tiny
python3 python/prepare.py qwen
mkdir -p results/local
scripts/test.sh --output results/local/verification.json
scripts/bench.sh results/local
# Optional independent baselines. Skip setup-torch if its packages are already local.
scripts/baselines.sh setup-torch
scripts/baselines.sh torch results/local
scripts/baselines.sh llama results/local
```

Reproducing all runs requires disk space for model inputs, their converted copies, the CUDA toolkit, and optional baselines. The PyTorch install uses a disk-backed temporary directory. For standard toolkit installs already on PATH, run `scripts/setup.sh` without the CUDA argument. For another GPU configure the CUDA architecture directly with CMake. Keep the same source revision and CUDA implementation for comparisons. With an existing checkout after a restart, reuse intact checkpoints and build directories. An incremental build reports when the binaries are already current.

Keep the laptop on its normal AC power profile, identify other GPU activity, and record thermal state if extending the results. The archived run used a shared WSL host. GPU work from CUDA-Accelerated LLM Inference Engine and the independent baselines was serialized. CPU contention and dynamic GPU clocks still affect timings. Record new sessions with their workload and environment JSON.

To reproduce NVIDIA profiling, put `nsys`, `ncu`, and Compute Sanitizer on PATH or set the script overrides below. WSL exposes several NVIDIA tools with driver-dependent capabilities. See the [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/).

```bash
profiling/run.sh sanitizer
NSYS=/path/to/nsys profiling/run.sh systems results/local
NCU=/path/to/ncu profiling/run.sh compute results/local
```

Verify the archived CSV and JSON pairs, then regenerate the diagrams, plots, and portfolio exports without a GPU.

```bash
python3 benchmarks/verify_exports.py
python3 scripts/diagrams.py
python3 scripts/plots.py
python3 scripts/export_portfolio.py
```

Use `python3 benchmarks/verify_exports.py --repeat results/local` after completing the native and independent baseline runs at the default sample counts. It checks matching workload IDs and settings, the CUDA event workload matrix, and FP32 greedy parity. Keep each timing session in a separate output directory.

Inspect the compiled register and shared-memory usage with `cuobjdump --dump-resource-usage build/nanoinfer | c++filt`. Inspect the FP16 Tensor Core instructions using `cuobjdump --dump-sass build/nanoinfer`. Use a CUDA 12.8-compatible or newer disassembler.

The benchmark defaults to two warmups and seven measured runs. Set `NANOINFER_BENCH_WARMUP` or `NANOINFER_BENCH_REPEATS` to change the request runs. The separate CUDA event kernel harness retains its fixed sampling protocol.
