"""Verify benchmark exports and optionally compare a repeat session with the archive."""
import argparse
import csv
import json
import math
from pathlib import Path

from run import ROOT, summarize

RESULTS = ROOT / "results"
KERNEL_FIELDS = ("kernel", "m", "n", "k", "median_us", "p95_us", "tflops",
                 "effective_gb_s", "samples", "iterations_per_sample")
CONFIG_FIELDS = ("model", "engine", "format", "kernel", "attention", "selection",
                 "prompt_tokens", "generated_tokens", "chunk", "warmup", "repeats")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def number(value):
    return math.isfinite(value) and value > 0


def validate_trial(run, path):
    result = run["result"]
    if len(run["input_ids"]) != run["prompt_tokens"]:
        raise ValueError(f"{path}: wrong input token count")
    if len(result["generated"]) != run["generated_tokens"]:
        raise ValueError(f"{path}: wrong generation budget")
    if len(result["trials"]) != run["repeats"] or not result["trials"]:
        raise ValueError(f"{path}: wrong repeat count")
    for trial in result["trials"]:
        steps = trial["decode_steps_ms"]
        if (len(steps) != run["generated_tokens"] - 1 or
                not all(map(number, (*steps, trial["prefill_ms"], trial["ttft_ms"], trial["decode_ms"]))) or
                not math.isclose(sum(steps), trial["decode_ms"], rel_tol=1e-5)):
            raise ValueError(f"{path}: invalid decode samples or phase timing")


def validate_kernels(path):
    rows = read_csv(path)
    if not rows or tuple(rows[0]) != KERNEL_FIELDS:
        raise ValueError(f"{path}: invalid kernel summary columns or missing rows")
    keyed = {}
    for row in rows:
        key = (row["kernel"], *(int(row[field]) for field in ("m", "n", "k")))
        med, tail = float(row["median_us"]), float(row["p95_us"])
        iterations = 10 if key[0] in ("eager_128_launches", "graph_128_nodes") else 30
        if (key in keyed or not number(med) or not number(tail) or tail < med or
                int(row["samples"]) != 11 or int(row["iterations_per_sample"]) != iterations):
            raise ValueError(f"{path}: invalid CUDA event summary for {key}")
        keyed[key] = row
    return keyed


def validate_session(directory):
    tables = {}
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text())
        csv_path = path.with_suffix(".csv")
        if "metrics" in data and path.stem.startswith("kernels"):
            rows = list(validate_kernels(csv_path).values())
            if len(rows) != len(data["metrics"]):
                raise ValueError(f"{path}: wrong CUDA event row count")
            for row, entry in zip(rows, data["metrics"]):
                if (row["kernel"] != entry["kernel"] or
                        any(float(row[field]) != entry[field] for field in KERNEL_FIELDS[1:])):
                    raise ValueError(f"{path}: CUDA event CSV and JSON differ")
        if "runs" not in data:
            continue
        rows = read_csv(csv_path)
        if not rows or len(data["runs"]) != len(rows):
            raise ValueError(f"{path}: wrong request row count")
        runs = {}
        for run, row in zip(data["runs"], rows):
            validate_trial(run, path)
            expected = {key: str(value) if value is not None else ""
                        for key, value in summarize(run).items()}
            if expected != row:
                raise ValueError(f"{path}: request CSV does not match the trial data")
            key = tuple(run[field] for field in CONFIG_FIELDS)
            if key in runs:
                raise ValueError(f"{path}: duplicate workload {key}")
            runs[key] = run
        tables[path.name] = runs
    if not tables:
        raise ValueError(f"{directory}: no request results")
    return tables


def fp32_parity(tables):
    groups = {}
    for source, runs in tables.items():
        for run in runs.values():
            if run["format"] == "f32":
                groups.setdefault((run["model"], run["prompt_tokens"]), []).append((source, run))

    report = []
    for (model, count), runs in sorted(groups.items()):
        if len(runs) < 2:
            continue
        reference = runs[0][1]
        pairs = []
        for source, run in runs:
            if reference["input_ids"] != run["input_ids"] or reference["result"]["generated"] != run["result"]["generated"]:
                raise ValueError(f"{source}: FP32 workload or greedy mismatch ({model}, {count} tokens)")
            pairs.append({"file": source, "engine": run["engine"], "projection": run["kernel"],
                          "attention": run["attention"], "selection": run["selection"]})
        report.append({"model": model, "prompt_tokens": count, "generated_tokens": reference["generated_tokens"],
                       "input_and_output_ids_match": True, "runs": pairs})
    return report


def compare_sessions(archive, repeat):
    if archive.keys() != repeat.keys():
        raise ValueError("Repeat session has a different set of request benchmark tables")
    compared = 0
    changed = []
    for source, originals in archive.items():
        candidates = repeat[source]
        if originals.keys() != candidates.keys():
            raise ValueError(f"{source}: repeat session used different request configurations")
        for key, original in originals.items():
            candidate = candidates[key]
            if original["input_ids"] != candidate["input_ids"]:
                raise ValueError(f"{source}: repeat session input IDs differ for {key}")
            if original["result"]["generated"] != candidate["result"]["generated"]:
                changed.append((source, key))
            compared += 1
    for source, key in changed:
        print(f"Generated IDs changed in {source}: {key}")
    print(f"Matched {compared} request configurations and input sequences, "
          f"with {compared - len(changed)} identical generated sequences.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=Path, help="compare a complete repeat session with results/")
    args = parser.parse_args()
    archive = validate_session(RESULTS)
    parity = fp32_parity(archive)
    if len(parity) != 4:
        raise ValueError("Expected two overlapping FP32 prompt lengths per model")
    saved = json.loads((RESULTS / "baseline-parity.json").read_text())
    if parity != saved:
        raise ValueError("Recorded FP32 baseline parity disagrees with the archive")
    print("Verified archived request summaries, CUDA event summaries, and FP32 baseline parity.")
    if args.repeat:
        repeat = validate_session(args.repeat)
        if fp32_parity(repeat) != parity:
            raise ValueError("Repeat FP32 baseline coverage differs from the archive")
        kernel_rows = validate_kernels(args.repeat / "kernels.csv")
        if kernel_rows.keys() != validate_kernels(RESULTS / "kernels-vector.csv").keys():
            raise ValueError("Repeat CUDA event workload differs from the vector session")
        compare_sessions(archive, repeat)


if __name__ == "__main__":
    main()
