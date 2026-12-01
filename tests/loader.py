"""Reject malformed checkpoint headers and invalid run budgets before inference."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile


def reject(binary, model, diagnostic, **overrides):
    options = {"backend": "cpu", "model": model, "tokens": "1,3", "new-tokens": "0",
               "context": "256"} | overrides
    command = [str(binary)]
    for key, value in options.items():
        command += ["--" + key, str(value)]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 1 or diagnostic not in result.stderr:
        raise AssertionError(f"{command}: expected {diagnostic!r}, got {result.stderr!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    with args.model.open("rb") as source:
        header = source.read(64)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder) / "bad.nano"
        tmp.write_bytes(b"invalid!" + header[8:])
        reject(args.binary, tmp, "unrecognized NanoInfer model")
        tmp.write_bytes(header)
        reject(args.binary, tmp, "truncated model weights")
        changed = bytearray(header)
        struct.pack_into("<I", changed, 8 + 13 * 4, 1)
        tmp.write_bytes(changed)
        reject(args.binary, tmp, "unsupported flags")
    reject(args.binary, args.model, "token outside vocabulary", tokens="1,32000")
    reject(args.binary, args.model, "invalid token budget", context=2, **{"new-tokens": 2})
    reject(args.binary, args.model, "context exceeds model limit", context=257)
    print("model loader and context boundary checks passed")


if __name__ == "__main__":
    main()
