# Release notes

## v0.1.0

- C++17 CPU and CUDA backends for batch-one TinyStories 15M and Qwen2.5-0.5B inference.
- CPU primitive tests and archived, workload-matched GPU results, including the post-restart repeat. Checkpoints and tokenizers are fetched separately.
- Published results characterize one laptop GPU and fixed workloads. They do not measure multi-user serving or establish Q4 model quality.
