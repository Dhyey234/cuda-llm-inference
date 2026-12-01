# CUDA-Accelerated LLM Inference Engine figures

| Engineering diagrams | Measured figures |
|---|---|
| [Transformer layers](architecture.svg) | [Kernel throughput and bandwidth](kernel-performance.svg) |
| [Inference execution](pipeline.svg) | [Precision, memory, and error](precision-tradeoffs.svg) |
| [GPU memory hierarchy](gpu-memory.svg) | [Prompt-length scaling](context-scaling.svg) |
| [Thread-block tiling](cuda-tiling.svg) | [Median and p95 request latency](latency.svg) |
| [Causal attention](attention.svg) | [CUDA host API time](cuda-api-time.svg) |
| [KV-cache layout](kv-cache.svg) | [FP32 roofline](roofline.svg) |

`scripts/diagrams.py` generates the implementation diagrams. `scripts/plots.py` reads the checked-in timing CSV and numerical verification JSON. See [BENCHMARKS.md](../BENCHMARKS.md) for the workload scope.
