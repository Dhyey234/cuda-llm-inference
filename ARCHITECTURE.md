# Architecture

![Transformer architecture](assets/architecture.svg)

The text frontend in `python/infer.py` encodes once, runs the native token CLI, and decodes the resulting IDs. The native program builds one `Model`, one `Device`, and one mutable `Engine`. The CPU and CUDA backends implement the same operator interface. Checkpoints are converted offline. The runtime maps the packed file read-only and derives typed tensor views by validating the header and payload boundaries. CPU projections borrow those views for the engine's lifetime. CUDA copies weights once and applies the requested storage format at load.

A prefill call divides the prompt into chunks. Each chunk goes through every layer before the next chunk starts. Within a layer, Q/K/V, the attention output, and the three feed-forward projections run on the entire chunk. RoPE uses absolute positions. K and V are written before attention reads them, and each query only sees positions through its own. Only the last row of the last prompt chunk reaches the vocabulary projection. Decode feeds one token through the same layers with GEMV and appends one slot per layer.

For each layer the execution is

```text
h = RMSNorm(x)
q, k, v = Wq h + bq, Wk h + bk, Wv h + bv
q, k = RoPE(q, k, absolute_position)
k_cache[t], v_cache[t] = k, v
x = x + Wo attention(q, k_cache[:t+1], v_cache[:t+1])
h = RMSNorm(x)
x = x + Wdown (SiLU(Wgate h) ⊙ Wup h)
logits = Wvocab RMSNorm(x)   # after the final layer
```

CUDA folds residual addition into the next normalization where the dependency permits it. The intermediate residual buffer is reused across layers. FP32 KV consists of two contiguous arrays with indexing `[layer][position][kv_head][head_channel]`. A query head reads KV head `query_head / (n_heads / n_kv_heads)`. With two KV heads and fourteen query heads in Qwen, this arrangement stores seven times fewer KV elements than duplicating the keys for each query head.

An `Engine` owns and reuses token buffers, intermediate activations, per-layer cache and logits. The device object must outlive it. `reset()` moves the cursor to zero. New positions are overwritten and the causal limit excludes stale slots. A CUDA stream serializes token upload, all kernel dependencies, and readback. Host sampling reads the logits. CUDA greedy selection can instead reduce logits on-device and return one token ID.
