# Optimization results

## Reuse changed projection costs

On the 32 × 896 × 896 FP32 workload, one thread per result took 1,074.6 µs. Shared tiling reduced that to 112.5 µs, and cuBLAS took 36.6 µs. At 128 × 2,048 × 1,024, custom tiling reached 0.56 TFLOP/s and cuBLAS reached 3.54 TFLOP/s. Shared tiling made adjacent weight reads coalesced and reused both operands within a block. Remaining costs include one accumulator per thread, synchronization at each K tile, and repeated weight loads by blocks serving different token tiles. [Kernel measurements](results/kernels.csv)

FP16 WMMA reduced the same two tiled workloads to 63.6 µs and 501.6 µs. `cuobjdump --dump-sass` showed `HMMA.16816.F32` in `tensor_project`. Each block uses just one warp, stages FP16 operands through shared memory, and converts activations inside the K loop. The maximum resident-block limit constrains this design even with enough registers and shared memory. The observed prefill gain includes changed arithmetic and storage precision.

In the decode-shaped 1 × 151,936 × 896 FP32 GEMV, warp-per-row reduction and aligned vector loads reached 171.6 GB/s effective bandwidth. cuBLAS on the same shape reached 171.5 GB/s effective bandwidth. The 128 MiB device copy delivered 149.7 GB/s by counting both aggregate logical bytes read and written. These are effective bandwidth calculations. Data locality, transaction behavior, and distinct copy paths can let a kernel's logical rate exceed the copy measurement. [Kernel measurements](results/kernels.csv)

## Packing alone was insufficient

The scalar low-bit GEMV fetches fewer bytes, but each lane reconstructs and scales one code at a time. On the same synthetic vocabulary shape, follow-up Q4 GEMV measured 2,354.7 µs with scalar loads and 1,549.1 µs with four-code vectors. The vector path uses aligned loads for both activations and packed weights and applies the group scale to each four-term dot product. Q8 improved from 2,945.6 µs to 1,845.7 µs in the same session. Scalar Q4 trailed scalar Q8 in the original 128-token request despite lower allocated memory. The repeat reversed that ordering. Vectorization improved the vocabulary-shaped Q8 and Q4 GEMV in both sessions. [Post-restart ablation](results/restart/README.md) The tiled prompt GEMM uses the same quantization path across these variants. [Vectorization ablation](results/kernels-vector.csv)

The vectorized Q8 kernel uses 40 registers per thread versus 48 for the scalar Q8 kernel. Vectorized and scalar Q4 both use 39. Static register counts suggest that the vectorized Q8 path has a higher possible resident warp count. They do not establish achieved occupancy. The gain also reflects fewer scale operations and a different instruction schedule. [Compiled resource metadata](results/kernel-resources.csv)

## Fusion and context

Residual+RMSNorm combines two dependent operations in one CUDA launch. In the primer workload, standalone RMSNorm and standalone residual took 12.2 µs and 4.2 µs, while the fused path took 7.9 µs. These small timings are sensitive to queue gaps. Elementwise SwiGLU combines activation and multiplication, and the rotary kernel appends K/V in the same pass. [Primitive measurements](results/kernels.csv)

The online attention path reads history in short tiles, normalizes with a running maximum and denominator, and avoids the global score array. At 1,024 Qwen prompt tokens, classic Q4 decode delivered 87.5 tokens/s versus 47.1 for online attention. Blocks handle one query head at a time. Work within each block serializes over tiles, and each tile introduces shared-memory barriers. Classic attention retains more time-axis parallelism for QK. Both variants use the same causal limits and GQA cache. [Context runs](results/contexts.csv)

## Launch overhead and transfer dependencies

A CUDA Graph containing 128 identical residual kernel nodes took 133.6 µs median versus 534.2 µs for 128 eager submissions on the same stream. The graph was instantiated before timed iterations. Shape, pointer, and scheduling choices differ for a real decode step where positions and visible lengths change. The CUDA-Accelerated LLM Inference Engine model executor uses eager launches. The microbenchmark checks launch overhead for fixed residual buffers. It provides no measured full-model graph speedup. [Launch microbenchmark](results/kernels.csv)

All model weights, caches, and activation buffers stay allocated across a sequence. Low-bit load uses a bounded 16 MiB FP32 staging buffer one matrix at a time. CUDA greedy uses two reductions and a scalar D2H transfer. The host path synchronizes after reading the vocabulary vector so the CPU can sample. Token and weight uploads use `cudaMemcpyAsync` on the same stream and synchronize at the public buffer boundary. The current stage lifetimes prevent transfer/compute overlap. Separating ownership of pinned staging from execution would be prerequisite to testing double-buffered uploads.

![FP32 roofline](assets/roofline.svg)

The FP32 reference roof uses 2,560 cores and 1,695 MHz advertised boost for a nominal 8.68 TFLOP/s and 149.7 GB/s from the oversize copy for the bandwidth line. Arithmetic intensity is `2 × M × N × K / logical operand and output bytes`. GEMV sits near 0.5 FLOP/byte and is governed by weight traffic. GEMM moves toward the compute side. Both axes report experiment-level estimates with no cache-residency correction. NVIDIA's advertised boost range and the shared WSL workload make the horizontal line a nominal reference. [NVIDIA laptop specifications](https://www.nvidia.com/en-eu/geforce/laptops/30-series/)
