# Learn CUDA-Accelerated LLM Inference Engine by tracing a token

## 1. Understand the C++ ownership model

Start in `src/main.cpp`. Follow a token parsed from the CLI into a `std::vector<int>`. The engine borrows a `Device` reference and owns its buffers through RAII. `Model::Mapping` closes the file descriptor after mapping and unmaps on destruction. A const pointer prevents accidental writes to model data. In CPU mode, the weight view is borrowed, so destroy the engine before the model. In CUDA mode, the deleter captures the allocation size and shared usage counter so memory gets freed during errors too.

Try this. add a guard for a truncated payload and verify that a one-byte-short fixture exits with a controlled error. Walk through which destructors run.

## 2. Translate matrix geometry to GPU geometry

A projection with T tokens, D input channels, and R output channels computes `[T,D] × [R,D]ᵀ → [T,R]`. Read `naive_project`, then trace one output through `tiled_project`. Threads execute in warps of 32 on streaming multiprocessors. Blocks share CUDA shared memory and synchronize with block barriers. Other blocks cannot use that memory. Registers are private. Global memory is large and slower to access. Lane-contiguous addresses tend to require fewer memory transactions.

With 16×16 tiling, one shared activation value is reused by multiple output rows and one weight by multiple prompt rows. Walk the bounds when T=19 and D=37. Explain why reducing launch overhead alone cannot fix an output tile with a long K loop. In `matvec`, follow the warp shuffle reduction. In `tensor_project`, identify the FP16 operand conversion and FP32 accumulator.

Try this. calculate the approximate FLOPs and minimum logical bytes for M=32, N=896, K=896. Derive arithmetic intensity. Compare against the measured roofline.

## 3. Derive attention and RoPE

For one query `q` and visible keys `k_j`, compute `s_j = q·k_j / sqrt(head_dim)`. Subtract the maximum visible score before exponentiation. Output is `Σ softmax(s)_j v_j`. For a query at position t, future terms are excluded. The split-half rotary transform treats channels i and i+head_dim/2 as a 2D vector and rotates it by `t × theta^(-2i/head_dim)`. Rotations on K and Q introduce position-dependent phase differences into their dot products.

Locate the causal bound in the classic score, softmax and value kernels. Derive how a later tile can contribute when it raises the running softmax maximum. Follow the attended vector through the output projection, residual, second norm, and the SiLU gate. The SwiGLU gate is `x/(1+exp(-x))` multiplied by the independently projected up branch.

Try this. write a two-head causal attention example in NumPy, then share one KV head and confirm the two outputs can still differ because Q differs.

## 4. Separate prefill, decode, and cache state

Prefill projects multiple tokens per launch, which increases reuse. Decode appends one slot and repeatedly streams the weights for GEMV. In Qwen, seven query heads share each KV head. Count bytes from dimensions rather than tensor names. Write out the offset for layer 7, position 95, KV head 1, and channel 13.

Try this. feed the same token IDs through prefill chunk sizes 1, 17 and 32. Compare logits at every prefix. Add a second unrelated prompt after reset and check independent parity.

## 5. Quantize and measure

Grouping weights limits the effect of an outlier to 32 channels. A group scale is `maxabs / max_code` and the code is a rounded, clamped integer. The rounding error is bounded by half a scale in the absence of floating-point roundoff. Q4 storage consumes 16 code bytes plus four scale bytes per full group. Q8 consumes 32 plus four. Compare dequantization error, downstream logit RMSE, and token changes as distinct effects.

For CUDA events, warm up the work, use the same stream, synchronize after the stop event, and report multiple samples. For request timing, time on the host through token availability. Inspect the profiler before assuming the roofline explains every gap. Memory coalescing, instruction dependencies, register allocation, launch latency, and occupancy interact. Keep quantization error and peak memory beside throughput when recommending a format.
