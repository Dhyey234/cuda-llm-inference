"""Benchmark fixed-token workloads and export raw trials plus median and p95 summaries."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from infer import tokenizer
from prepare import MODELS, ROOT


def provenance():
    try:
        fields = ["name", "compute_cap", "memory.total", "driver_version",
                  "clocks.max.sm", "clocks.max.memory"]
        gpu = next(csv.reader(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
            text=True).splitlines()))
        gpu = dict(zip(fields, map(str.strip, gpu)))
    except (OSError, subprocess.CalledProcessError):
        gpu = {}
    model_name = next((row.split(":", 1)[1].strip() for row in Path("/proc/cpuinfo").read_text().splitlines()
                       if row.startswith("model name")), platform.processor())
    return {"timestamp": datetime.now().astimezone().isoformat(), "system": platform.platform(),
            "cpu": model_name, "gpu": gpu, "model_revisions": {k: v[1] for k, v in MODELS.items()}}


def workloads(alias, sizes, generated):
    encode, _ = tokenizer(ROOT / "models/cache" / alias)
    text = ("Once upon a time, a young fox wanted to see the stars. She walked to the hill and "
            "waited for the sun to set. The night sky was clear, and the first star appeared.")
    tokens = encode(((text + " ") * (max(sizes) // 10 + 1)).strip())
    for n in sizes:
        yield tokens[:n], generated


def native(binary, folder, tokens, args, length, generated, backend, fmt, kernel, attention, selection):
    with tempfile.TemporaryDirectory() as temp:
        record = Path(temp) / "trial.json"
        command = [str(binary), "--model", str(folder / "model.nano"), "--tokens", ",".join(map(str, tokens)),
                   "--context", str(length + generated), "--chunk", str(args.chunk),
                   "--new-tokens", str(generated), "--ignore-eos", "1", "--warmup", str(args.warmup),
                   "--repeat", str(args.repeats), "--backend", backend, "--format", fmt,
                   "--kernel", kernel, "--attention", attention, "--selection", selection, "--metrics", str(record)]
        response = json.loads(subprocess.check_output(command, text=True))
        out = json.loads(record.read_text())
        out["generated"] = response["tokens"]
        out["selection"] = {"cuda": {"host": "host argmax with full-logit transfer",
                                     "device": "GPU argmax with scalar transfer"},
                            "cpu": {"host": "host argmax"}}[backend][selection]
        out["memory_accounting"] = "runtime device allocations" if backend == "cuda" else "CPU-owned scratch"
        return out


def p95(samples):
    ordered = sorted(samples)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def summarize(run):
    trials = run["result"]["trials"]
    prompt = run["prompt_tokens"]
    latencies = [value for trial in trials for value in trial["decode_steps_ms"]]
    return {key: run[key] for key in ("model", "engine", "format", "kernel", "attention",
                                      "prompt_tokens", "generated_tokens", "selection")} | {
        "prefill_tokens_per_s": median(prompt * 1000 / t["prefill_ms"] for t in trials),
        "ttft_ms": median(t["ttft_ms"] for t in trials), "ttft_p95_ms": p95([t["ttft_ms"] for t in trials]),
        "decode_tokens_per_s": median(len(t["decode_steps_ms"]) * 1000 / t["decode_ms"] for t in trials),
        "decode_step_ms": median(latencies), "decode_step_p95_ms": p95(latencies),
        "load_ms": run["result"]["load_ms"], "peak_bytes": run["result"]["peak_bytes"],
        "allocated_bytes": run["result"]["allocated_bytes"],
    }


def append(runs, **run):
    runs.append(run)
    summary = summarize(run)
    print(f"{run['model']} {run['engine']} {run['format']} {run['kernel']} {run['attention']} "
          f"n={run['prompt_tokens']} TTFT={summary['ttft_ms']:.2f} ms "
          f"decode={summary['decode_tokens_per_s']:.2f} tok/s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--binary", type=Path, default=ROOT / "build/nanoinfer")
    p.add_argument("--lengths", type=int, nargs="+", default=[32, 128])
    p.add_argument("--new-tokens", type=int, default=17)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--matrix", choices=("tiny", "precision", "contexts", "torch", "cpu", "quant-vector", "llama", "f32"), default="precision")
    p.add_argument("--selection", choices=("host", "device"), default="host")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(a.lengths) <= 0 or a.new_tokens < 2 or a.repeats < 1 or a.warmup < 0:
        p.error("require positive lengths and repeats, at least two new tokens, and nonnegative warm-up")
    folder = ROOT / "models/cache" / a.model
    runs = []
    for tokens, generated in workloads(a.model, a.lengths, a.new_tokens):
        common = {"model": a.model, "prompt_tokens": len(tokens), "generated_tokens": generated,
                  "input_ids": tokens, "warmup": a.warmup, "repeats": a.repeats, "chunk": a.chunk}
        if a.matrix == "torch":
            from torch_baseline import measure
            for fmt, dtype in (("f32", "float32"), ("f16", "float16")):
                result = measure(a.model, folder, tokens, generated, a.warmup, a.repeats, dtype)
                append(runs, **common, engine="pytorch-sdpa", format=fmt, kernel="library",
                       attention="sdpa", selection="device", result=result)
            continue
        if a.matrix == "llama":
            cmd = [str(ROOT / ".tools/llama-bin/llama_baseline"),
                   str(ROOT / ".tools/llama-bin/llama-b12870"), str(folder / "model-f32.gguf"),
                   ",".join(map(str, tokens)), str(a.chunk), str(generated),
                   str(a.warmup), str(a.repeats)]
            result = json.loads(subprocess.check_output(cmd, text=True))
            result.update({"selection": "host argmax with full-logit transfer",
                           "memory_accounting": "unavailable from the public baseline API",
                           "release": "b12870", "kv_format": "f32", "cuda_offload": "all layers"})
            append(runs, **common, engine="llama.cpp", format="f32", kernel="library",
                   attention="classic", selection="host", result=result)
            continue
        configurations = {
            "f32": [("cuda", "f32", "tiled", "classic")],
            "tiny": [("cpu", "f32", "tiled", "classic"), ("cuda", "f32", "naive", "classic"),
                     ("cuda", "f32", "tiled", "classic"), ("cuda", "f32", "tiled", "online")],
            "precision": [("cuda", f, "tiled", "classic") for f in ("f32", "f16", "q8", "q4")],
            "contexts": [("cuda", "q4", "tiled", v) for v in ("classic", "online")],
            "quant-vector": [("cuda", f, "vector-quant", "classic") for f in ("q8", "q4")],
            "cpu": [("cpu", "f32", "tiled", "classic")],
        }
        for backend, fmt, kernel, attention in configurations[a.matrix]:
            selection = a.selection if backend == "cuda" else "host"
            result = native(a.binary.resolve(), folder, tokens, a, len(tokens), generated,
                            backend, fmt, kernel, attention, selection)
            append(runs, **common, engine="nano-" + backend, format=fmt, kernel=kernel,
                   attention=attention, selection=selection, result=result)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.with_suffix(".json").write_text(json.dumps({"environment": provenance(), "runs": runs}, indent=2) + "\n")
    rows = [summarize(run) for run in runs]
    with a.output.with_suffix(".csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
