# Implementation status · November 30, 2026

| Phase | Verified result |
|---|---|
| Environment | RTX 3050 Ti visible through WSL2, SM 8.6, 4,096 MiB. Built with a repository-local CUDA 12.8.93 toolchain and GCC 13.4 for CUDA. CPU-only builds used GCC 15.2. |
| Primitives | CPU and CUDA deterministic projection, normalization, RoPE, causal GQA, packing, activation and argmax tests passed. |
| Projection optimizations | Shared tiles, vectorized GEMV, WMMA, grouped low-bit storage and vector-quant decode measured against the naive and cuBLAS baselines. |
| Runtime | Native checkpoint load, chunked prefill, decode, cache reset, allocator ownership, tied embeddings and sampling exercised. |
| Pretrained execution | TinyStories 15M and Qwen2.5-0.5B generated actual text. Full-logit and greedy comparisons used an independent NumPy oracle. |
| Context and quantization | Validated 256-token TinyStories and 1,025-token Qwen FP32 prefill with chunk and online comparisons. FP16/Q8/Q4 logit errors and vectorized decode parity are recorded. |
| Profiling | Nsight Systems API trace, device CUDA events, graph microbenchmark and compiled resources recorded. GPU hardware counters and Compute Sanitizer instrumentation were blocked by host configuration. |
| Baselines | CPU, naive CUDA, optimized CUDA, cuBLAS, PyTorch SDPA, and llama.cpp runs recorded locally with raw data. FP32 output IDs matched on overlapping workloads. |
| Documentation and review | Reproduction steps, diagrams, plots, case study, portfolio metadata, learning guide and interview exercises included. Result exports were validated against the raw measurements. |

The project targets local batch-one generation.

The post-restart pass reused the cached CUDA and CPU builds, reproduced the model verification, and saved a second benchmark session. [Post-restart validation](results/restart/README.md)

Follow-up experiments include real decode graph capture with evolving KV state, double-buffered staging, a more parallel long-context attention kernel, and broader quantization quality evaluation. GPU memory instrumentation and achieved occupancy require a host configuration that exposes those tools. [Evidence](results/) · [Known limits](LIMITATIONS.md)
