# GPU systems interview preparation

### Why is decoding often memory-bound while prefill can be compute-bound?

For projection `[T,D] × [R,D]ᵀ`, the dominant weights use roughly `R × D × bytes_per_weight`. The product performs `2 × T × R × D` FLOPs. With a large matrix and small T, intensity is roughly `2T / bytes_per_weight` FLOP/byte. Decode T=1 barely reuses weights. Increasing T creates reuse, but actual cache, stores, artificial tile tails, and dequantization can shift the bottleneck. Inspect results for the same workload across formats. Explain why the per-model token rate also depends on attention, transfers, synchronization, and other layers.

### What happens when a new attention tile contains a bigger score?

For old maximum `m` and new maximum `m'`, rescale old softmax mass and numerator by `exp(m-m')` before adding new terms expressed relative to `m'`. Failing to rescale overweights the old tile. Failing to mask the last tile leaks future tokens. Trace `attention_online` and identify synchronization between score publication, probability rescaling, and value consumption.

### Where can the cache become incorrect despite correct outputs on the first token?

Wrong absolute positions, incorrect cache offsets, partial chunk overwrites, incorrect GQA head assignment, and future reads can be hidden on the first token. This runtime appends K/V before attention and masks each query independently. Long-context regression across chunk sizes and NumPy prefix parity exercise those invariants. A targeted test can poison masked V so illegal reads manifest as NaN.

### How would you prove Tensor Cores were exercised?

Find `mma_sync` in the compiled kernel, disassemble cubin and inspect SM 8.6 matrix instructions, then compare kernels under identical shapes and verify numerics. Hardware counters would quantify utilization when permission allows. Throughput improvement alone cannot identify the instruction path. Explain why small tiles, conversions, or register count may still leave performance on the table.

### Can you infer an optimized kernel's DRAM bandwidth from elapsed time?

Logical bytes divided by time gives effective bandwidth. When data remains in cache or multiple blocks re-read it, logical bytes and physical traffic diverge. Use an oversize device copy as an empirical ceiling, and use hardware counters for actual DRAM bytes where supported. Compare event and request timing to distinguish compute/traffic from launch and host sampling.

## Implementation walkthroughs

- Draw the sequence from `python/prepare.py` to `Model::Model`, `Engine::State`, and a CUDA matrix. Explain why layout validation precedes upload and why explicit dtype conversion happens at pack time.
- Step through a chunk beginning at position 32, then one decode token. Identify the residual held between layer boundaries and the final vocabulary projection's input.
- Compare CPU's borrow semantics with the CUDA buffer deleter. Explain how RAII behaves when a device allocation fails partway through loading.

## Independent exercises

1. Implement masked stable NumPy softmax from scratch and show it remains finite for logits near 1,000.
2. Write and test a CUDA transpose for 17×19 matrices, first with a naive kernel and then with padded shared memory. Collect event timings and reason about bank conflicts.
3. Implement a scalar pack/unpack for Q4 including odd-sized rows and all-zero groups. Compare exact nibble order to the native unpacker.
4. Build a KV-cache test with two prompts sharing a prefix and simulate unrelated stale cache entries. Verify why positions and lengths determine cache reuse.
5. Profile a single forward and justify the first change you would benchmark. Keep an ablation with the same inputs and precision.

Describe your own reproduction, explanations, changes, and experimental work precisely. The initial code and artifacts were built with Codex.
