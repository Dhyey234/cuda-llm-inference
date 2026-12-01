"""Render only figures backed by the checked-in timing and verification data."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
colors = {"f32": "#69b1ff", "f16": "#62e2ba", "q8": "#f0b867", "q4": "#d8a7f7"}

mpl.rcParams.update({
    "figure.facecolor": "#101a2b", "axes.facecolor": "#162237", "savefig.facecolor": "#101a2b",
    "text.color": "#dbe6f5", "axes.labelcolor": "#dbe6f5", "axes.edgecolor": "#415470",
    "xtick.color": "#dbe6f5", "ytick.color": "#dbe6f5", "font.family": "DejaVu Sans",
    "axes.grid": True, "grid.alpha": 0.16, "axes.axisbelow": True, "svg.fonttype": "none",
    "svg.hashsalt": "nanoinfer", "figure.dpi": 150, "legend.frameon": False,
})


def rows(filename):
    with (RESULTS / filename).open() as stream:
        return list(csv.DictReader(stream))


def finish(fig, filename):
    fig.savefig(ASSETS / filename, bbox_inches="tight", pad_inches=0.28, metadata={"Date": None})
    plt.close(fig)


def projections(kernels):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), layout="constrained")
    fig.suptitle("Projection kernels on the RTX 3050 Ti Laptop", fontsize=17, x=0.04, ha="left")
    variants = ("naive_f32", "optimized_f32", "optimized_f16", "optimized_q8", "optimized_q4", "cublas_f32")
    labels = ("Naive", "Tiled/GEMV", "FP16", "Q8", "Q4", "cuBLAS")
    palette = ("#8193af", *colors.values(), "#eb829b")
    for ax, m, label, field in [(axes[0], 128, "GEMM · 128 × 2048 × 1024", "tflops"),
                                 (axes[1], 1, "GEMV · 1 × 151936 × 896", "effective_gb_s")]:
        lookup = {r["kernel"]: r for r in kernels if int(r["m"]) == m}
        values = [float(lookup[v][field]) for v in variants]
        ax.bar(labels, values, color=palette)
        ax.set_title(label, loc="left", fontsize=12)
        ax.set_ylabel("TFLOP/s" if m > 1 else "Effective GB/s")
        ax.tick_params(axis="x", rotation=23, labelsize=9)
        ax.margins(y=0.12)
    finish(fig, "kernel-performance.svg")


def precision(native, verify, torch, vector):
    data = [r for r in native if r["prompt_tokens"] == "128"]
    formats = [r["format"] for r in data]
    palette = [colors[f] for f in formats]
    names = ["FP32", "FP16", "Q8", "Q4"]
    measured = [float(r["decode_tokens_per_s"]) for r in data]
    torch = [r for r in torch if r["prompt_tokens"] == "128"]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.6), layout="constrained")
    fig.suptitle("Qwen2.5-0.5B · precision and memory trade-offs", fontsize=17, x=0.04, ha="left")
    axes[0].bar(names, measured, color=palette)
    if torch:
        axes[0].scatter([names[formats.index(r["format"])] for r in torch],
                        [float(r["decode_tokens_per_s"]) for r in torch],
                        label="PyTorch SDPA", marker="D", color="#f4e8f7", zorder=3)
    vector = [r for r in vector if r["prompt_tokens"] == "128"]
    if vector:
        axes[0].scatter([names[formats.index(r["format"])] for r in vector],
                        [float(r["decode_tokens_per_s"]) for r in vector],
                        label="Vectorized GEMV", marker="^", color="#f9f6a0", zorder=4)
    if torch or vector:
        axes[0].legend(fontsize=8)
    axes[0].set_ylabel("Decode tokens/s · 128-token prompt")
    axes[1].bar(names, [float(r["peak_bytes"]) / 2**20 for r in data], color=palette)
    axes[1].set_ylabel("Peak tracked GPU allocations (MiB)")
    axes[2].bar(names, [verify[f]["rmse"] for f in formats], color=palette)
    axes[2].set_ylabel("First-step logit RMSE vs. NumPy")
    axes[2].set_yscale("log")
    finish(fig, "precision-tradeoffs.svg")


def contexts(data):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), layout="constrained")
    fig.suptitle("Qwen2.5-0.5B Q4 · context scaling", fontsize=17, x=0.04, ha="left")
    for attn, label, color in [("classic", "Classic", colors["f32"]), ("online", "Tiled online", colors["q4"])]:
        values = [r for r in data if r["attention"] == attn]
        x = [int(r["prompt_tokens"]) for r in values]
        axes[0].plot(x, [float(r["ttft_ms"]) for r in values], color=color, label=label, marker="o")
        axes[1].plot(x, [float(r["decode_tokens_per_s"]) for r in values], color=color, label=label, marker="o")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(v) for v in x])
        ax.set_xlabel("Prompt tokens")
        ax.legend()
    axes[0].set_ylabel("Time to first token (ms)")
    axes[1].set_ylabel("Decode tokens/s")
    finish(fig, "context-scaling.svg")


def latency(data):
    data = [r for r in data if r["prompt_tokens"] == "128"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle("Qwen2.5-0.5B · request latency", fontsize=17, x=0.04, ha="left")
    names = [r["format"].upper() for r in data]
    stages = [(axes[0], "ttft_ms", "ttft_p95_ms", "Time to first token"),
              (axes[1], "decode_step_ms", "decode_step_p95_ms", "One decode step")]
    for ax, med, pct, name in stages:
        ax.bar(names, [float(r[med]) for r in data], color=[colors[r["format"]] for r in data], label="Median")
        ax.scatter(names, [float(r[pct]) for r in data], color="white", label="p95", marker="_", s=110)
        ax.set_title(name, loc="left")
        ax.set_ylabel("Milliseconds")
        ax.legend()
    finish(fig, "latency.svg")


def profile(data):
    entries = [r for r in data if int(r["Total Time (ns)"]) >= 1_000_000]
    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    ax.set_title("CUDA runtime API time · TinyStories Q4", loc="left", fontsize=16, pad=15)
    ax.barh([r["Name"] for r in entries], [int(r["Total Time (ns)"]) / 1e6 for r in entries],
            color=["#f0b867"] + ["#69b1ff"] * (len(entries) - 1))
    ax.invert_yaxis()
    ax.set_xlabel("Accumulated host API duration (ms) · startup, warmup, generation and teardown")
    finish(fig, "cuda-api-time.svg")


def roofline(kernels):
    specs = json.loads((RESULTS / "gpu-specs.json").read_text())
    peak = 2 * specs["cuda_cores"] * specs["advertised_max_boost_mhz"] / 1e6
    bandwidth = float(next(r["effective_gb_s"] for r in kernels if r["kernel"] == "device_copy"))
    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
    ax.set_title("FP32 roofline · RTX 3050 Ti Laptop", loc="left", fontsize=17, pad=18)
    intensity = np.geomspace(0.22, 200, 200)
    ax.plot(intensity, np.minimum(peak, bandwidth / 1000 * intensity), color="#d6e5f7",
            label=f"Roof · {bandwidth:.0f} GB/s device copy · {peak:.2f} TFLOP/s nominal")
    labels = {"naive_f32": ("Naive", "#8193af", "s"), "optimized_f32": ("Shared tile / GEMV", colors["f32"], "o"),
              "cublas_f32": ("cuBLAS FP32", "#eb829b", "^")}
    for variant, (name, color, marker) in labels.items():
        matched = [r for r in kernels if r["kernel"] == variant]
        ax.scatter([1000 * float(r["tflops"]) / float(r["effective_gb_s"]) for r in matched],
                   [float(r["tflops"]) for r in matched], label=name, color=color, marker=marker, s=52, zorder=3)
    ax.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOP / logical byte)",
           ylabel="Measured TFLOP/s")
    ax.legend(fontsize=9)
    finish(fig, "roofline.svg")


if __name__ == "__main__":
    kernels = rows("kernels.csv")
    runs = rows("qwen.csv")
    torch = rows("qwen-torch.csv") if (RESULTS / "qwen-torch.csv").exists() else []
    projections(kernels)
    precision(runs, json.loads((RESULTS / "verification.json").read_text())["qwen"], torch,
              rows("qwen-vector.csv"))
    profile(rows("profile-api.csv"))
    contexts(rows("contexts.csv"))
    latency(runs)
    roofline(kernels)
