# Reproduce the portfolio results

From the CUDA-Accelerated LLM Inference Engine repository, follow the [reproduction guide](../docs/REPRODUCIBILITY.md). Run `scripts/bench.sh` for raw trial timings and CSV summaries. For the Qwen Q4 result, use the `quant-vector` workload with device greedy selection. For the FP32 comparison, use the `precision` workload. Each exported benchmark record points to the precise source file and row keys. The quantized output quality checks are tracked separately from throughput.

Run `PYTHONPATH=.tools/python python3 scripts/plots.py` and `python3 scripts/export_portfolio.py` from the root to regenerate the measured graphics and project export from checked-in data.
