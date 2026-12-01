# CUDA-Accelerated LLM Inference Engine

CUDA-Accelerated LLM Inference Engine runs batch-one transformer inference in C++17 and CUDA. The native runtime maps a converted checkpoint, executes decoder layers with a KV cache, and selects output tokens. CPU and CUDA backends share the model format. The CUDA backend offers classic and online attention as well as FP32, Q8 and Q4 weight paths.

![Decoder architecture](assets/architecture.svg)

## Quick start on CPU

On Linux or Ubuntu WSL, install a C++17 compiler, CMake 3.24 or later and Ninja. Python and model downloads are unnecessary for the native primitive test.

```bash
sudo apt-get install g++ cmake ninja-build
NANOINFER_JOBS=2 scripts/build.sh cpu
ctest --test-dir build-cpu --output-on-failure
```

For text inference and experiment tooling, use Python 3.14 on Ubuntu 26.04 x86-64 or another Python environment with wheels for the pinned packages. A virtual environment keeps them local. The model preparation script checks the pinned model, config and tokenizer hashes before conversion.

```bash
sudo apt-get install python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r python/requirements.txt
python python/prepare.py tiny
python python/infer.py tiny 'Once upon a time' \
  --binary build-cpu/nanoinfer --backend cpu --new-tokens 16
```

## Optional CUDA

Install a compatible NVIDIA driver on the host. CUDA 12.8 with compute capability 8.6 is the archived setup. An installed toolkit works on PATH, or `scripts/setup.sh cuda` provisions the workspace-local toolchain on Linux x86-64. Budget disk for the toolkit, model downloads, converted checkpoints and optional baselines. Change the target architecture explicitly in CMake for another GPU. [CUDA and WSL](https://docs.nvidia.com/cuda/wsl-user-guide/) · [Full reproduction](docs/REPRODUCIBILITY.md)

```bash
NANOINFER_JOBS=2 scripts/build.sh
python python/prepare.py qwen
python python/infer.py qwen 'The capital of France is' --format q4 \
  --kernel vector-quant --selection device --new-tokens 24
```

## Results and evidence

The initial and post-restart Qwen2.5-0.5B experiments recorded 160.8 and 211.4 median decode tokens/s for vector Q4, compared with 61.9 and 67.2 for native FP32. Both used the same RTX 3050 Ti Laptop GPU and a batch-one, 128-token prompt with chunk size 32, classic attention and device greedy selection. The tracked CUDA allocation peaks were 310.7 MiB and 1,890.6 MiB respectively for Q4 and FP32. These runs measure fixed workloads on one laptop. FP32 numerical agreement, the Q4 trade-off, and the separate kernel microbenchmarks have different scopes. [Methodology](BENCHMARKS.md) · [Repeat results and variance](results/restart/README.md) · [Limitations](LIMITATIONS.md)

After installing the Python requirements, verify archived results without a GPU or model download.

```bash
python benchmarks/verify_exports.py --repeat results/restart
```

- [Runtime architecture](ARCHITECTURE.md), [kernels](CUDA_KERNELS.md) and [optimization trade-offs](OPTIMIZATION.md)
- [Numerical verification](VERIFICATION.md), [model revisions and checksums](models/README.md), and [sample completions](results/samples.json)
- [MIT license](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md) and [release notes](CHANGELOG.md)

The initial implementation, benchmarks and assets were developed with Codex assistance. [Project record](portfolio/CASE_STUDY.md)
