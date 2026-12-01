# CUDA-Accelerated LLM Inference Engine on a 4 GiB RTX 3050 Ti Laptop GPU

CUDA-Accelerated LLM Inference Engine runs two pretrained decoder models through its own C++/CUDA executor. TinyStories 15M provided a small check of model layout, tokenization, and causal state. Qwen2.5-0.5B added grouped-query attention, a roughly 152,000-entry vocabulary, and a meaningful GPU memory budget.

![Transformer architecture](architecture.svg)

For the 128-token Qwen prompt, vectorized Q4 ran at **160.8 median decode tokens/s** with **310.7 MiB peak tracked GPU allocations**. Its median time to first token was **244.1 ms**. The FP32 run required **1,890.6 MiB** of tracked peak allocations, and FP16 Tensor Core prefill reached the first token in **163.1 ms**. These figures describe the original session with fixed batch-one inputs and a 17-token generation budget. A repeat on the same host measured 211.4 median decode tokens/s and the same 310.7 MiB peak tracked allocations for vectorized Q4. Timing varied across the two sessions. [Repeat session](../results/restart/README.md) [Raw Q4 results](../results/qwen-vector.json) · [FP32 and FP16 results](../results/qwen.json)

The key decode experiment held the Q4 weights constant and changed how a warp read them. Each lane unpacked four nearby codes, formed a local dot product, and multiplied by one group scale. Median vocabulary GEMV latency moved from **2.355 ms to 1.549 ms** on the same 151,936 × 896 shape. End-to-end output quality is a separate question. Qwen's first-step logit RMSE was **1.027** for Q4 and **0.071** for Q8 against NumPy on the verification prompt. [Kernel ablation](../results/kernels-vector.csv) · [Verification](../results/verification.json)

![Precision and memory trade-offs](visuals/precision-tradeoffs.svg)

The negative result was online attention. It removed global score scratch, but at 1,024 prompt tokens its serial tile recurrence reduced Q4 decode from **87.5 to 47.1 tokens/s** in the scalar-quant context experiment. That finding kept classic attention as the default. [Context scaling](../results/contexts.csv)

## Résumé wording

- Project description suitable for review. “CUDA-Accelerated LLM Inference Engine is a Codex-assisted C++/CUDA transformer inference project that ran Qwen2.5-0.5B on a 4 GiB RTX 3050 Ti Laptop GPU. A fixed 128-token experiment measured 160.8 median decode tokens/s and 310.7 MiB peak tracked allocations with vectorized Q4.”
- After personally reproducing the result. “Reproduced and analyzed custom CUDA transformer inference, comparing FP32, Tensor Core FP16, Q8, and Q4 against independent NumPy, PyTorch, and cuBLAS baselines.”
- After personally completing an extension. State the specific kernel or test you changed, the fixed comparison workloads, and the measured effect.

Initial implementation, benchmarking, and assets were produced with Codex. See [reproduction instructions](REPRODUCE.md) for the exact setup.
