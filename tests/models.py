"""Model parity, decoding, quantization and full-context regressions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from infer import tokenizer
from prepare import ROOT
from reference import Reference


def native(binary, folder, tokens, context, **options):
    with tempfile.TemporaryDirectory() as temp:
        path, trace = Path(temp) / "logits", Path(temp) / "trace"
        cmd = [str(binary), "--model", str(folder / "model.nano"), "--tokens",
               ",".join(map(str, tokens)), "--context", str(context), "--ignore-eos", "1"]
        if options.get("selection") != "device":
            cmd += ["--logits", str(path), "--trace", str(trace)]
        for key, value in options.items():
            cmd += ["--" + key.replace("_", "-"), str(value)]
        generated = json.loads(subprocess.check_output(cmd, text=True))["tokens"]
        if not path.exists():
            return None, generated, None
        return np.fromfile(path, dtype="<f4"), generated, np.fromfile(trace, dtype="<f4")


def errors(reference, actual):
    delta = (actual - reference).astype(np.float64)
    return {"max_abs": float(np.max(np.abs(delta))),
            "rmse": float(np.sqrt(np.mean(delta**2))),
            "greedy_match": int(actual.argmax()) == int(reference.argmax())}


def assert_close(label, reference, actual, error_limit, match=True):
    measurement = errors(reference, actual)
    if not measurement["max_abs"] <= error_limit or (match and not measurement["greedy_match"]):
        raise AssertionError(f"{label}: {measurement}, permitted max={error_limit}")
    return measurement


def run(alias, binary, cpu_only):
    folder = ROOT / "models/cache" / alias
    model = Reference(folder)
    encode, _ = tokenizer(folder)
    prompt = ("Once upon a time, there was a little girl named Lily." if alias == "tiny"
              else "The capital of France is")
    tokens = encode(prompt)
    generation = []
    expected_trace = []
    for _ in range(5):
        logits = model(tokens + generation)
        expected_trace.append(logits)
        generation.append(int(logits.argmax()))
    expected = expected_trace[0]
    records = {}
    backends = ["cpu"] if cpu_only else ["cpu", "cuda"]
    for backend in backends:
        actual, got, trace = native(binary, folder, tokens, 128, backend=backend, new_tokens=len(generation))
        if got != generation:
            raise AssertionError(f"{alias} {backend}: expected greedy {generation}, got {got}")
        np.testing.assert_allclose(trace.reshape(len(generation), -1), expected_trace,
                                   rtol=0, atol=0.001 if alias == "qwen" else 0.0003)
        records[backend] = assert_close(backend, expected_trace[-1], actual, 0.001)
    if cpu_only:
        return records

    _, device_tokens, _ = native(binary, folder, tokens, 128, selection="device", new_tokens=len(generation))
    if device_tokens != generation:
        raise AssertionError(f"{alias} GPU argmax: expected {generation}, got {device_tokens}")
    records["device_greedy_match"] = True

    cases = {"f32": (0.001, 0.001), "f16": (0.12, 0.025), "q8": (1.0, 0.35), "q4": (12.0, 3.0)}
    for fmt, (max_abs, rmse) in cases.items():
        actual, _, _ = native(binary, folder, tokens, 128, format=fmt, new_tokens=0)
        measured = assert_close(fmt, expected, actual, max_abs, match=fmt == "f32")
        if measured["rmse"] > rmse:
            raise AssertionError(f"{fmt}: {measured}, permitted RMSE={rmse}")
        records[fmt] = measured

    records["vector_quant"] = {}
    for fmt in ("q8", "q4"):
        scalar, tokens_scalar, _ = native(binary, folder, tokens, 128, format=fmt, new_tokens=5)
        vector, tokens_vector, _ = native(binary, folder, tokens, 128, format=fmt,
                                          kernel="vector-quant", new_tokens=5)
        if tokens_scalar != tokens_vector:
            raise AssertionError(f"{fmt}: vectorization changed the selected test sequence")
        records["vector_quant"][fmt] = assert_close(fmt + " vector parity", scalar, vector, 0.002)

    # Exercise updates through several chunks, then compare to a fresh full-prefix forward.
    length = 256 if alias == "tiny" else 1025
    long_tokens = (tokens * (1 + length // len(tokens)))[:length]
    large, _, _ = native(binary, folder, long_tokens, length, chunk=128, new_tokens=0)
    narrow, _, _ = native(binary, folder, long_tokens, length, chunk=17, new_tokens=0)
    online, _, _ = native(binary, folder, long_tokens, length, chunk=128, attention="online", new_tokens=0)
    records["long_context"] = {
        "tokens": length,
        "chunk_parity": assert_close("chunk parity", large, narrow, 0.002),
        "online_parity": assert_close("online parity", large, online, 0.002),
        "numpy_parity": assert_close("long NumPy parity", model(long_tokens), large, 0.002),
    }
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=ROOT / "build/nanoinfer")
    p.add_argument("--model", choices=("tiny", "qwen"), action="append")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    data = {alias: run(alias, a.binary.resolve(), a.cpu_only) for alias in (a.model or ["tiny", "qwen"])}
    text = json.dumps(data, indent=2) + "\n"
    print(text, end="")
    if a.output:
        a.output.write_text(text)


if __name__ == "__main__":
    main()
