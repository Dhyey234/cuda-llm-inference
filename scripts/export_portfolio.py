"""Export traceable project metrics and copy the selected generated diagrams."""
import csv
import json
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "portfolio"


def result(filename, **match):
    with (ROOT / "results" / filename).open() as stream:
        found = [row for row in csv.DictReader(stream)
                 if all(row[key] == str(value) for key, value in match.items())]
    if len(found) != 1:
        raise ValueError(f"{filename} contains {len(found)} rows for {match}")
    return found[0]


def metric(filename, field, unit, **match):
    entry = result(filename, **match)
    value = float(entry[field])
    if unit == "MiB":
        value /= 2**20
    return {"metric": field, "value": round(value, 4), "unit": unit,
            "basis": "measured", "source": "results/" + filename, "row": match}


common = {"prompt_tokens": 128, "selection": "device", "attention": "classic"}
q4 = {"format": "q4", "kernel": "vector-quant"} | common
f32 = {"format": "f32", "kernel": "tiled"} | common
export = {
    "schema_version": 1,
    "platform": "NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GiB), WSL2",
    "experiment_date": "2026-11-30",
    "aggregation": "Request figures use seven trials after two warmups, with sixteen timed decode steps per trial.",
    "metrics": [
        metric("qwen-vector.csv", "decode_tokens_per_s", "tokens/s", **q4),
        metric("qwen-vector.csv", "ttft_ms", "ms", **q4),
        metric("qwen-vector.csv", "peak_bytes", "MiB", **q4),
        metric("qwen.csv", "peak_bytes", "MiB", **f32),
        metric("qwen.csv", "ttft_ms", "ms", **({"format": "f16", "kernel": "tiled"} | common)),
        metric("kernels-vector.csv", "median_us", "us", kernel="vector_q4", m=1, n=151936, k=896),
        metric("kernels-vector.csv", "median_us", "us", kernel="optimized_q4", m=1, n=151936, k=896),
    ],
    "qualifications": [
        "Peak bytes count CUDA-Accelerated LLM Inference Engine's live device allocations, including temporary packing buffers.",
        "The FP32 and vector-quant request rows come from separate runs on the same host.",
        "Kernel figures summarize eleven CUDA event batches of thirty repetitions after ten warmup calls.",
        "The roofline uses a nominal FP32 compute ceiling and a measured copy bandwidth.",
        "Output accuracy depends on the model, prompt, and precision. See results/verification.json.",
    ],
}
(DESTINATION / "benchmarks.json").write_text(json.dumps(export, indent=2) + "\n")
visuals = DESTINATION / "visuals"
visuals.mkdir(exist_ok=True)
for name in ("context-scaling.svg", "precision-tradeoffs.svg", "kernel-performance.svg",
             "roofline.svg", "kv-cache.svg"):
    copyfile(ROOT / "assets" / name, visuals / name)
