# Limitations

- Single user, batch-one generation, one device, dense transformer layers, and no continuous batching, speculative decoding, or serving protocol.
- The native disk format stores FP32. Low-bit weights are packed at startup, so the package reduces live GPU storage while leaving downloaded and converted files on disk.
- The validated model family uses split-half RoPE. Sharded weights, sliding-window attention, RoPE scaling, expert layers, multimodal inputs, and unrelated model layouts are outside the converter's present scope.
- Full context allocation may exceed GPU capacity. For Qwen2.5-0.5B the KV cost is 24,576 bytes per position, or 768 MiB at 32,768 positions. Classic attention adds `chunk × query_heads × context × 4` bytes of score scratch. Read the measured verification context before treating a theoretical position limit as tested.
- Low-bit projection performs dequantization and FP32 arithmetic with reported format-dependent logit error. The workload-level error measurements cover selected prompts and are insufficient to establish general downstream quality or perplexity.
- GPU memory measurements count runtime allocations. Driver context, display workload and third-party allocator reserves require different accounting.
- The host transfers logits for temperature sampling and logit dumps. The benchmark's device-greedy option transfers a scalar each token.
