# Verification review

- The CPU and CUDA engines consume the same native tensor layout. An independent NumPy forward pass consumes the source tensors directly and recomputes the entire prefix. The models agree within the recorded FP32 tolerance, including when native chunk boundaries change.
- The cuBLAS projection comparator requests pedantic FP32 and uses the same matrix orientation and dimensions. The compiled WMMA kernel contains Tensor Core instructions. The copy ceiling and compiled registers describe measured or static properties, and the profile report records which hardware counters were unavailable.
- Exact benchmark input IDs and expected output IDs are retained in the raw JSON. The independent PyTorch and llama.cpp comparisons reproduce the FP32 token sequences. Timing differences include library scheduling and cache implementation differences.
- Device buffer bounds are covered by odd-dimension, context, causal-mask and cache parity tests. Host ASan and UBSan passed for the CPU primitives, parser/CLI rejection cases, and TinyStories inference. CUDA instrumented memory verification remains pending host debugger access.
- The preview data and résumé language point back to raw files. Repository-local dependencies, downloaded weights, converted models and profiler reports are excluded from Git.

The [reproduction guide](REPRODUCIBILITY.md) contains engine, baseline, and profiler commands. Qualification of the evidence is recorded in [BENCHMARKS.md](../BENCHMARKS.md) and [LIMITATIONS.md](../LIMITATIONS.md).
