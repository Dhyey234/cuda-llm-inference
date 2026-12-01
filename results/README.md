# Measurement evidence

The JSON files contain per-trial wall-clock timing where available. CSV files summarize the same benchmark conditions. `kernels.csv` and `kernels-vector.csv` are two separate CUDA event sessions. The second adds scalar/vectorized Q8 and Q4 comparisons under one session. Validate the inference exports with `PYTHONPATH=.tools/python python3 benchmarks/verify_exports.py`.

The [post-restart validation](restart/README.md) includes a separate set of request trial JSON files and CUDA event summaries. The plots and portfolio continue to use the original measurements.

Additional evidence includes [numerical verification](verification.json), [FP32 baseline parity](baseline-parity.json), [profile coverage](profile-status.json), [compiled resources](kernel-resources.csv), [Tensor Core instructions](sass-evidence.txt), and [generated text](samples.json). The raw CUDA profiler reports and optional benchmark toolchains live in ignored local directories.
