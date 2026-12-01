# Verification

`scripts/test.sh` runs deterministic primitive regressions, corrupt checkpoint/CLI rejection checks, and pretrained-model comparisons. The CPU-only workflow uses `scripts/test.sh cpu`. The C++ suite uses fixed seed 806, with double-precision scalar reference calculations for projections, normalization, rotation, and attention. It tests ragged dimensions, partial warp groups, packed all-zero groups, causal reads beyond 128 tokens, grouped-query head mapping, and elementwise tails. Selected argmax tie cases span multiple CUDA blocks.

`tests/models.py` reads the original Safetensors weights via the full-prefix NumPy oracle. The oracle forms the causal matrix and repeats GQA keys explicitly. CUDA-Accelerated LLM Inference Engine appends cache entries and uses grouped indexing in device kernels. The test compares five greedy steps and their full vocabulary vectors, compares vectorized and scalar quantized decode, and compares long prefill using two chunk widths and two attention implementations.

| Check | Absolute tolerance or criterion |
|---|---|
| FP32 primitive projection | 0.00015 |
| FP16 WMMA projection | 0.025, including FP16 conversion of activations |
| RMSNorm and SwiGLU | 0.000002 and 0.000001 |
| RoPE and controlled GQA attention | 0.00003 |
| FP32 model decode traces | Tiny 0.0003, Qwen 0.001 |
| Full-context, chunk, and online attention parity | 0.002 and same greedy ID |
| First-step FP16, Q8, or Q4 quantization | Maximum absolute deviation 0.12, 1.0, or 12.0, plus RMSE gates 0.025, 0.35, or 3.0 |
| Vectorized vs. scalar quantized decode | Exact greedy sequence over five sample steps and max difference 0.002 on the final vector |

For the observed errors, see [verification.json](results/verification.json). The initial FP32 model comparison included a full 256-token TinyStories prompt and a 1,025-token Qwen prompt. Quantized formats were compared against the FP32 oracle on representative prompts. Quality conclusions are limited to those checked inputs.

Run `profiling/run.sh sanitizer` to use NVIDIA Compute Sanitizer. The scripts cover device memory accesses, shared-memory race hazards, and defined global reads in pretrained generation.
