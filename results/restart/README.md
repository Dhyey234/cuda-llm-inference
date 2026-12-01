# Post-restart validation · November 30, 2026

CUDA-Accelerated LLM Inference Engine reused all three build trees and the cached TinyStories, Qwen, and llama.cpp model files. Ninja reported no work for the CUDA, CPU-only, and CPU sanitizer builds. The checkpoint config, tokenizer, and Safetensors files matched the SHA-256 manifest. The run used Ubuntu 26.04.1 on WSL2 (kernel 6.18.40.1), an Intel Core i7-11370H, and an RTX 3050 Ti Laptop GPU (SM 8.6, 4,096 MiB, driver 596.71). The cached CUDA build used Toolkit 12.8.93 and GCC 13.4.0. The CPU-only build used GCC 15.2.0. [Checkpoint revisions and source hashes](../../models/README.md) · [Build and binary provenance](provenance.json)

## Correctness

Both CPU and CUDA primitive tests passed, as did the CPU-only build and the loader and CLI rejection checks. The CUDA-enabled NumPy verification output was byte-identical to the original, including CPU and CUDA FP32 greedy sequences and logit tests on both models, device argmax, first-step quantization error, scalar and vectorized Q8/Q4 parity, and 256-token TinyStories and 1,025-token Qwen prefill. The Python text CLI also reproduced both archived text samples. The host ASan and UBSan build passed CPU primitives, loader and CLI rejection checks, and TinyStories oracle parity. [Verification output](verification.json) · [Test settings and tolerances](../../VERIFICATION.md)

## Request timing

These are independently measured sessions on the same laptop. The Qwen rows in the first table used batch one, 128 input tokens, chunk size 32, classic attention, device greedy selection, and 17 generated tokens. Two warmups preceded seven measured trials and 16 timed decode steps per trial. The peak figures count CUDA-Accelerated LLM Inference Engine's own live CUDA allocations. Input IDs, options, timestamps, and per-step samples are in the JSON files.

| Qwen format | Original TTFT (ms) | Repeat TTFT (ms) | Original decode (tok/s) | Repeat decode (tok/s) | Peak tracked (MiB), both |
|---|---:|---:|---:|---:|---:|
| FP32 | 235.7 | 221.3 | 61.9 | 67.2 | 1,890.6 |
| FP16 WMMA | 163.1 | 169.1 | 100.8 | 107.5 | 958.4 |
| Q8 scalar | 245.3 | 226.7 | 112.8 | 127.7 | 546.2 |
| Q4 scalar | 232.8 | 196.0 | 109.8 | 146.6 | 310.7 |
| Q8 vectorized | 267.5 | 198.2 | 141.2 | 171.4 | 546.2 |
| Q4 vectorized | 244.1 | 189.1 | 160.8 | 211.4 | 310.7 |

Vectorized Q4 again delivered the highest median decode throughput in the matrix. Scalar Q4 trailed scalar Q8 in the original session and led it in the repeat. At 1,024 input tokens, online attention again lowered Q4 end-to-end decode throughput, from 107.6 tokens/s with classic attention to 53.4 tokens/s in the repeat. The original pair was 87.5 and 47.1 tokens/s. The sessions used ordinary WSL scheduling and dynamic GPU clocks. The comparison shows the timing variation observed across these two sessions. [Original request evidence](../../BENCHMARKS.md) · [Repeat precision trials](qwen.json) · [Repeat vector trials](qwen-vector.json) · [Repeat context trials](contexts.json)

Across all 41 repeated request configurations, the inputs and generated IDs matched the original, including the independently run PyTorch and llama.cpp baselines. At 128 Qwen input tokens, CUDA-Accelerated LLM Inference Engine FP32 host greedy and llama.cpp FP32 measured 69.7 and 71.7 decode tokens/s, respectively. PyTorch SDPA measured 43.7 tokens/s in FP32 and 54.0 in FP16. PyTorch uses a different prefill schedule, cache, and selection path. The one-thread CPU Qwen request at 32 input tokens measured 2.26 decode tokens/s. [Host greedy trials](qwen-host.json) · [llama.cpp trials](qwen-llama.json) · [PyTorch trials](qwen-torch.json) · [CPU trials](qwen-cpu.json)

## CUDA event timing

The 151,936 × 896 vocabulary-shaped GEMV used 11 timed batches of 30 repetitions after 10 warmups. Vectorized Q4 improved on scalar Q4 in both sessions. The fixed 128-node graph also beat eager launches in both sessions, with medians of 118.5 µs and 417.5 µs respectively in the repeat. Full-model decode still uses eager launches.

| GEMV variant | Original median (µs) | Repeat median (µs) |
|---|---:|---:|
| Q8 scalar | 2,945.6 | 1,530.3 |
| Q8 vectorized | 1,845.7 | 1,054.7 |
| Q4 scalar | 2,354.7 | 1,871.5 |
| Q4 vectorized | 1,549.1 | 1,433.0 |

The 32-token synthetic attention workload with a 512-token cache favored online attention in the repeat (581.5 vs. 656.0 µs). This workload uses a batch of queries in one invocation. The 1,024-token model experiment times autoregressive single-token decode, where online attention lagged in both sessions. Event CSVs retain summary statistics for each condition. The harness does not persist individual event-batch durations. The roofline's 8.68 TFLOP/s FP32 ceiling is a nominal estimate derived from advertised specifications. Its original 149.7 GB/s copy reference was measured and the repeat measured 164.3 GB/s. [Original GEMV ablation](../kernels-vector.csv) · [Repeat CUDA event evidence](kernels.csv) · [Roofline methodology](../../OPTIMIZATION.md)

## Profiling coverage

Nsight Systems captured host CUDA API activity. Its device-kernel and device-memory reports had no data. Nsight Compute returned `ERR_NVGPUCTRPERM`. Compute Sanitizer memcheck failed to initialize the WDDM debugger interface, and the script stopped before racecheck and initcheck. GPU-side sanitizer findings, achieved occupancy, and hardware bandwidth counters remain unavailable on this host. The CUDA event timings and allocator peaks use their own measurement paths. [Repeat profile status](profile-status.json) · [Repeat CUDA API summary](profile-api.csv)

## Reproduce

Run the [reproduction commands](../../docs/REPRODUCIBILITY.md) using a new output directory. The archive and this repeat can be compared offline from the repository root.

```bash
PYTHONPATH=.tools/python python3 benchmarks/verify_exports.py --repeat results/restart
```

The benchmark data and graphics used by the portfolio retain the original session. The repeat adds an independent check of the reported trade-offs and shows the size of timing variation on this host.
