# NanoInfer

NanoInfer is a C++17 and CUDA implementation of batch-one transformer inference. It runs the pretrained TinyStories 15M and Qwen2.5-0.5B models locally, using custom kernels for projections, causal attention, normalization, rotary embeddings, and low-bit weight packing. PyTorch and llama.cpp are optional benchmark dependencies.

![Decoder architecture](assets/architecture.svg)

## Run locally

On Linux/WSL with an NVIDIA driver, use the installed toolkit or provision CUDA 12.8 in the repository. The build defaults to compute capability 8.6 and two compilation jobs. Python 3.12 or later, a C++ compiler, curl, and tar are needed for the local setup workflow.

```bash
scripts/setup.sh cuda
scripts/build.sh
export PYTHONPATH="$PWD/.tools/python"
python3 python/prepare.py tiny
python3 python/infer.py tiny 'Once upon a time, there was a little girl named Lily.' --new-tokens 32
python3 python/prepare.py qwen
python3 python/infer.py qwen 'The capital of France is' --format q4 \
  --kernel vector-quant --selection device --new-tokens 24
```

For a CPU-only build, run `scripts/setup.sh`, then `scripts/build.sh cpu`, and give the text CLI `--binary build-cpu/nanoinfer --backend cpu`. The native token-ID CLI has `--context`, `--chunk`, `--attention`, and `--logits` controls. The text CLI supports greedy generation and seeded temperature, top-k, and top-p sampling.

Pretrained continuations from both CUDA runs are in [samples.json](results/samples.json).

## Verify and benchmark

```bash
scripts/test.sh
scripts/bench.sh
profiling/run.sh sanitizer
```

- [Benchmark methodology and results](BENCHMARKS.md)
- [Numerical verification](VERIFICATION.md)
- [Architecture](ARCHITECTURE.md), [CUDA kernels](CUDA_KERNELS.md), and [optimization analysis](OPTIMIZATION.md)
- [Supported model and license provenance](models/README.md)
- [Reproduction, profiling, and baseline setup](docs/REPRODUCIBILITY.md)
- [Learning guide](LEARNING_GUIDE.md), [interview preparation](INTERVIEW_PREP.md), and [portfolio package](PORTFOLIO.md)

Model downloads, profiler reports, local tools, and build artifacts are excluded from Git. The archived measurements refer to the RTX 3050 Ti Laptop GPU in the local WSL environment. See [limitations](LIMITATIONS.md) for precision, context, and memory scope.
