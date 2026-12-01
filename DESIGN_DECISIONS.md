# Design decisions

| Decision | Reason | Cost |
|---|---|---|
| FP32 packed model cache | A small loader with no JSON dependency and an unambiguous weights layout | Qwen uses roughly 1.84 GiB of local converted disk storage |
| Map CPU weights and copy GPU weights | CPU avoids a duplicate model while GPU reads its own memory | GPU startup includes upload and optional packing |
| Separate model prep and text frontend | Reuse official tokenizers without putting a framework in the native executor | Text generation needs Python dependencies |
| Static KV sized to requested context | Simple offsets and no token-path device allocations | Variable-length or concurrent sessions would need a different cache manager |
| FP32 attention state and accumulators | Straightforward reference parity and stable softmax | KV footprint doubles relative to FP16 |
| Single stream | Ordering satisfies in-place Q rotation, score reuse, and one scratch arena per engine | Pages and transfers cannot overlap the device work |
| Host sampling plus optional device greedy | Exposes full logit traces and supports exact top-k/top-p on the host, with a scalar transfer option for greedy | GPU sampling currently supports greedy only |
| Independent NumPy full-prefix forward | Avoid sharing the native cache update, packing, and scheduling logic | Quadratic oracle memory and slow CPU evaluation at long context |
| Target SM 8.6 by default | Matches the requested Ampere laptop | Override the architecture explicitly for other supported targets |
