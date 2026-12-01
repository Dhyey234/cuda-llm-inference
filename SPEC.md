# CUDA-Accelerated LLM Inference Engine specification

CUDA-Accelerated LLM Inference Engine accepts one prompt and generates a single autoregressive sequence on a CUDA device or the CPU reference. Its CLI also accepts explicit token IDs and can emit FP32 logits for independent comparisons. Decode stops on model EOS by default, the requested token count, or the context budget validated before the run. Temperature zero selects the first maximum. Positive temperature applies the configured top-k before nucleus selection. A seeded generator makes sampling reproducible within a build.

The runtime supports compatible Llama and Qwen2 decoder checkpoints converted from a single Safetensors file. The supported operators are RMSNorm, split-half RoPE, dense causal attention, grouped-query or multi-head attention, and SiLU-gated feed-forward layers. Qwen2 uses QKV bias. Optional tied input and output weights share storage. Each sequence starts at absolute position zero.

Batch-one decode, chunked prefill, fixed-capacity FP32 KV cache, and CUDA weight formats FP32, FP16, signed Q8, and signed Q4 define the supported paths. FP16 prefill uses WMMA with FP32 accumulation. Q8 and Q4 use floating-point accumulation after dequantization. The CPU reference accepts FP32. Context allocation equals the requested capacity and may fail if the available device memory is insufficient.

Acceptance requires reproducible pretrained text generation, independent logit and autoregressive checks, direct primitive tests, and actual target-device data with workloads and provenance. Track format-specific errors and provide an explicit limit around any performance comparison.
