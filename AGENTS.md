# CUDA-Accelerated LLM Inference Engine contributor instructions

- Work within this repository and keep CUDA compilation to two parallel jobs unless a user asks otherwise.
- Test CPU and CUDA primitives, then compare model logits and greedy output against the NumPy oracle. Record exact checkpoints, options, sample counts, and hardware for results.
- Treat timing CSV and raw JSON as evidence. Update the plots and portfolio exports from those files when replacing a measured session. Label derived estimates, missing metrics, and non-equivalent baselines.
- Keep downloaded checkpoints, build trees, local toolchains, and profiler binaries out of Git.
- Use the C++ and CUDA runtime for inference. Python may prepare models, tokenize text, verify outcomes, and run baselines.
