# CUDA kernels

| Stage | Implementation | What drives the cost |
|---|---|---|
| Reference projection | One thread per output scalar, serial K reduction | Strided weight access across threads and repeated activation loads |
| Tiled projection | 16×16 output tile, two shared memory tiles, K tail zero-fill | Tile reuse, shared synchronization, and edge utilization |
| FP16 prefill | One warp per 16×16 WMMA tile, FP16 operands, FP32 accumulation | Conversion of activations, shared staging, and tile utilization |
| Decode projection | One cooperative warp per output row, shuffle reduction, aligned FP32 `float4` loads | Matrix bytes, instruction cost of dequantization, and warp utilization |
| Normalize and residual | One block per token, two-level block reduction; optional adjacent residual addition | Reduction barriers and activation width |
| RoPE/cache | A thread handles both halves of a rotary pair and appends K/V | Transcendentals, position and group indexing |
| Classic attention | Warp per causal dot product; separate stable softmax and weighted-value kernels | Global score traffic and per-head serial reduction over V |
| Online attention | One block per query head, four time positions per tile, running max/mass/numerator | Synchronizations and low parallelism for long single-query histories |
| Elementwise | Flat grid; SwiGLU combines SiLU and multiply | Launch overhead and global activation traffic |
| Pack/Unpack | Warp per group on upload; dequantization inline in projections or through gather | Scale load, signed decode, and short last groups |
| Argmax | Two reduction kernels, lowest ID wins ties | Extra launches versus avoided D2H vocabulary readback |

In the tiled projection, CUDA block x indexes output rows and y indexes prompt rows. A tile load uses neighboring x lanes for contiguous K. The transposed shared weight tile has a padded pitch of 17 to reduce bank conflicts during staging. The accumulator stays in a register. FP32 GEMV uses vector reads only when row widths permit 16-byte alignment. Float outputs accumulate in FP32 in all CUDA formats.

The packer chooses one FP32 scale per 32 columns of each row. Q8 uses codes in [-127, 127]. Q4 uses [-7, 7] packed as biased nibbles with offset 8. A zero group has scale 1, all codes zero, and a final short group is padded. Effective matrix traffic calculations count these padded codes and scale bytes.

The online kernel uses the stable recurrence for each tile with maximum `m'`. It combines previous mass and numerator after multiplying by `exp(m − m')` and adds the new tile's contributions. It restricts each score tile to the causal prefix. Its output scratch requirement per query is constant in context length. This implementation uses no cross-query tile reuse and is described as tiled online attention.

The `vector-quant` dispatch changes only Q8/Q4 matrix-vector multiplication for input widths divisible by four. Each lane loads one `float4` and either four signed bytes or a 16-bit packed code. A group scale multiplies the four-term dot product. Other shapes use the scalar-quant GEMV or the existing batched projection.
