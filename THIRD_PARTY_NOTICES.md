# Third-party notices

[MIT](LICENSE) applies to the original CUDA-Accelerated LLM Inference Engine source and documentation. The following components retain their upstream terms.

| Component | How it is used |
| --- | --- |
| TinyStories 15M | The project downloads the checkpoint, configuration and tokenizer at the pinned model revision. The model card identifies MIT and credits the TinyStories dataset and llama2.c ecosystem. [Pinned model card](https://huggingface.co/sdobson/tinystories-llama-15m/blob/6cc2bab8c4a55cce6f7532317af84a94bb340d5e/README.md) |
| Qwen2.5-0.5B | Apache-2.0 checkpoint and tokenizer downloaded separately at the pinned revision. [Pinned license](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/LICENSE) |
| PyTorch, Transformers and llama.cpp | Optional independently installed benchmark runtimes. The archived comparison records the workload and versions. [Baseline setup](docs/REPRODUCIBILITY.md) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12870) |
| CUDA, Python packages and build tools | Separate environment dependencies subject to their upstream licenses. [CUDA documentation](https://docs.nvidia.com/cuda/) · [Pinned direct requirements](python/requirements.txt) |

The repository includes hashes and short generated samples. Weights, tokenizers, toolchains and converted model files are downloaded or generated locally under ignored paths. [Model provenance and hashes](models/README.md)
