# Benchmarks

The measured target was an RTX 3050 Ti Laptop GPU, compute capability 8.6, with 4,096 MiB VRAM, Windows driver 596.71, and CUDA Toolkit 12.8.93. The WSL guest reported an Intel Core i7-11370H and 15 GiB of memory. Measurements were collected November 30, 2026 under a shared WSL workload.

A separate post-restart session repeated the benchmark matrix. Its timing and allocation comparisons are recorded alongside the original evidence. [Post-restart results](results/restart/README.md)

## End to end

Qwen2.5-0.5B, batch one, **128 input tokens**, 17 generated tokens. Seven measured trials followed two warm-up trials. The first generated token uses the prompt logits. Sixteen subsequent tokens make up timed decode.

| Engine and format | Median TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | p95 decode step (ms) | Peak tracked (MiB) |
|---|---:|---:|---:|---:|---:|
| CUDA-Accelerated LLM Inference Engine FP32 | 235.7 | 543.1 | 61.9 | 18.69 | 1,890.6 |
| CUDA-Accelerated LLM Inference Engine FP16 WMMA | 163.1 | 784.6 | 100.8 | 13.85 | 958.4 |
| CUDA-Accelerated LLM Inference Engine Q8 | 245.3 | 521.9 | 112.8 | 11.98 | 546.2 |
| CUDA-Accelerated LLM Inference Engine Q4 | 232.8 | 549.8 | 109.8 | 12.51 | 310.7 |
| CUDA-Accelerated LLM Inference Engine Q8 vectorized GEMV | 267.5 | 478.5 | 141.2 | 8.02 | 546.2 |
| CUDA-Accelerated LLM Inference Engine Q4 vectorized GEMV | 244.1 | 524.4 | 160.8 | 7.27 | 310.7 |
| PyTorch SDPA FP32 | 56.3 | 2,294.9 | 18.7 | 89.08 | 1,908.5 |
| PyTorch SDPA FP16 | 46.9 | 2,760.2 | 17.7 | 93.34 | 962.0 |
| llama.cpp FP32 | 72.9 | 1,760.8 | 61.1 | 18.10 | — |
| CUDA-Accelerated LLM Inference Engine FP32 host greedy | 269.3 | 475.7 | 60.2 | 20.23 | 1,890.6 |

The llama.cpp run used release b12870, a GGUF converted from the same Qwen checkpoint, FP32 K/V, classic attention, two CPU threads and full GPU layer offload. Compare it with CUDA-Accelerated LLM Inference Engine FP32 host greedy. Both submit 32-token chunks and select from full logits on the host. The PyTorch baseline used Torch 2.9.1+cu128, Transformers 5.4.0, SDPA, full-prompt prefill, dynamic KV, and CUDA argmax with scalar readback. Its FP16 path also uses a different activation and cache precision than CUDA-Accelerated LLM Inference Engine's. The results characterize each tested configuration. The checked FP32 baselines used identical input IDs and returned identical output IDs. [Parity and provenance](results/baseline-parity.json)

On TinyStories at a 32-token prompt, the FP32 CPU reference, naive CUDA and optimized CUDA delivered median decode throughput of 63.8, 339.2 and 828.1 tokens/s. Their first-token latencies were 190.9, 9.35 and 1.87 ms. At 128 tokens the same decode throughputs were 57.2, 270.1 and 628.6 tokens/s. This small model revisits a much smaller working set than Qwen. The CPU Qwen workload at 32 tokens measured 1.28 decode tokens/s on one inference thread. [TinyStories trials](results/tiny.json) · [Qwen CPU trials](results/qwen-cpu.json)

![Precision and memory](assets/precision-tradeoffs.svg)

## Timing definitions

- TTFT measures the wall clock from prepared prompt IDs to the first selected ID. Prefill throughput uses prompt tokens divided by the measured prefill phase. In CUDA device-selection runs, the phase ends after the first scalar readback. Host-selection runs end prefill after logit readback and time host argmax as part of TTFT.
- Decode throughput is the median of per-trial rates. Median and p95 per-token latency use the pooled decode-step samples. The p95 is nearest rank. Input IDs, output IDs, warm-up and repeat counts, per-step times, and environment are recorded in raw JSON.
- Load time includes context initialization, mapping and runtime buffers, and GPU upload/packing when applicable. It excludes tokenization and checkpoint conversion. It is one measurement per process with filesystem cache state uncontrolled. Across the 128-token CUDA-Accelerated LLM Inference Engine runs, FP32 took 1.71 s and vectorized Q4 took 1.56 s. CPU maps its weights without eagerly touching each page.
- CUDA-Accelerated LLM Inference Engine reports its own CUDA allocations. PyTorch reports `torch.cuda.max_memory_allocated`. These methods cover different allocator scopes. Driver residency, CUDA context overhead and pooled reserves are outside these figures. llama.cpp does not export a comparable peak counter through the baseline implementation.
- Kernel times are CUDA event measurements with ten warm-up calls and eleven sample batches. Each batch uses 30 repetitions, or ten graph/eager repetitions. Effective bandwidth counts logical input/output bytes, including packed scale bytes. FP32 cuBLAS uses pedantic mode.

## Data and figures

| Experiment | Summary | Evidence |
|---|---|---|
| TinyStories CPU, naive, tiled, online | [CSV](results/tiny.csv) | [JSON](results/tiny.json) |
| Qwen precision | [CSV](results/qwen.csv) | [JSON](results/qwen.json) |
| Vectorized Q8/Q4 | [CSV](results/qwen-vector.csv) | [JSON](results/qwen-vector.json) |
| Contexts 32 through 1,024 | [CSV](results/contexts.csv) | [JSON](results/contexts.json) |
| Qwen CPU reference | [CSV](results/qwen-cpu.csv) | [JSON](results/qwen-cpu.json) |
| Qwen FP32 host greedy | [CSV](results/qwen-host.csv) | [JSON](results/qwen-host.json) |
| PyTorch TinyStories | [CSV](results/tiny-torch.csv) | [JSON](results/tiny-torch.json) |
| PyTorch Qwen | [CSV](results/qwen-torch.csv) | [JSON](results/qwen-torch.json) |
| llama.cpp Qwen | [CSV](results/qwen-llama.csv) | [JSON](results/qwen-llama.json) |
| Initial CUDA kernels and cuBLAS | [CSV](results/kernels.csv) | [JSON](results/kernels.json) |
| Follow-up vectorized GEMV kernel ablation | [CSV](results/kernels-vector.csv) | [JSON](results/kernels-vector.json) |

[Kernel performance](assets/kernel-performance.svg) · [Context scaling](assets/context-scaling.svg) · [Latency](assets/latency.svg) · [GPU roofline](assets/roofline.svg) · [Profiling scope](profiling/README.md)
