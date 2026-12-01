# Model provenance and local storage

| Alias | Source | Model license | Published revision |
|---|---|---|---|
| tiny | [sdobson/tinystories-llama-15m](https://huggingface.co/sdobson/tinystories-llama-15m) | MIT | `6cc2bab8c4a55cce6f7532317af84a94bb340d5e` |
| qwen | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | Apache 2.0 | `060db6499f32faf8b98477b0a26969ef7d8b9987` |

`sha256.json` lists the expected bytes for each model, config, and tokenizer. Converted files go under ignored `models/cache/`. TinyStories publishes a SentencePiece tokenizer and a tied weight under the output key. Qwen uses a tokenizer JSON and BF16 model tensors. The converter expands BF16 by placing the source bits in the high half of FP32. Model licenses apply to the separately downloaded weights and tokenizers.

## NANOv001 format

The file starts with 64 bytes, little-endian. Eight bytes of ASCII magic are followed by 11 unsigned 32-bit fields, two FP32 fields, and one reserved zero field. Integer order is hidden dimension, FFN width, layer count, query heads, KV heads, head dimension, vocabulary, maximum context, EOS, tied flag, QKV bias flag. Floating order is RMS epsilon and RoPE theta. Dense FP32 tensors follow in row-major order with no padding.

Tensor order is embedding, then per layer attention norm, Q/K/V, optional q/k/v biases, O, feed-forward norm, gate/up/down, then final norm and optional untied vocabulary projection. Tensor dimensions are derived from the header. `runtime/model.cpp` rejects unknown flags, trailing bytes, and incomplete tensors.
