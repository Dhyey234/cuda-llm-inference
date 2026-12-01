"""Fetch pinned model inputs and convert single-file Safetensors to NANOv001."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "tiny": ("sdobson/tinystories-llama-15m", "6cc2bab8c4a55cce6f7532317af84a94bb340d5e",
             "tokenizer.model"),
    "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "tokenizer.json"),
}
DTYPES = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}


def fetch(alias, folder):
    repo, revision, tokenizer = MODELS[alias]
    manifest = json.loads((ROOT / "models" / "sha256.json").read_text())[alias]
    for name in ("config.json", "model.safetensors", tokenizer):
        destination = folder / name
        if destination.exists():
            with destination.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == manifest[name]:
                    continue
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true"
        temporary = destination.with_suffix(destination.suffix + ".part")
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(url, timeout=90) as response, temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    stream.write(chunk)
            if digest.hexdigest() != manifest[name]:
                raise ValueError(f"SHA-256 mismatch for {url}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def safetensors(path):
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if size > 16 * 1024 * 1024:
            raise ValueError("Safetensors header is too large")
        header = json.loads(stream.read(size))
    data = np.memmap(path, mode="r", dtype=np.uint8)
    return header, data, size + 8


def tensor(source, name, shape=None):
    header, data, base = source
    description = header[name]
    dimensions = tuple(description["shape"])
    if shape is not None and dimensions != shape:
        raise ValueError(f"{name}: expected {shape}, found {dimensions}")
    dtype = description["dtype"]
    start, end = description["data_offsets"]
    if not 0 <= start <= end <= len(data) - base:
        raise ValueError(f"{name}: bad tensor bounds")
    arr = data[base + start:base + end].view(DTYPES[dtype]).reshape(dimensions)
    if dtype == "BF16":
        return (arr.astype("<u4") << 16).view("<f4")
    return arr.astype("<f4", copy=False)


def convert(folder):
    c = json.loads((folder / "config.json").read_text())
    source = safetensors(folder / "model.safetensors")
    bias = c["model_type"] == "qwen2"
    if (c["model_type"] not in {"llama", "qwen2"} or c["hidden_act"] != "silu"
            or c.get("rope_scaling") or c.get("use_sliding_window") or c.get("rope_interleaved")
            or c.get("mlp_bias") or c.get("attention_bias", bias) != bias
            or c.get("use_mrope") or c.get("pretraining_tp", 1) != 1):
        raise ValueError("unsupported model architecture or options")
    d, h, layers = (c[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    heads, kv = c["num_attention_heads"], c["num_key_value_heads"]
    head = c.get("head_dim", d // heads)
    vocab = c["vocab_size"]
    tied = c["tie_word_embeddings"]
    if heads * head != d or head % 2 or heads % kv:
        raise ValueError("unsupported head dimensions")
    dest = folder / "model.nano"
    temporary = dest.with_suffix(".part")
    try:
        with temporary.open("wb") as out:
            out.write(struct.pack("<8s11I2fI", b"NANOv001", d, h, layers, heads, kv, head,
                                  vocab, c["max_position_embeddings"], c["eos_token_id"],
                                  tied, bias, c["rms_norm_eps"], c["rope_theta"], 0))

            def write(name, *shape):
                tensor(source, name, shape).tofile(out)

            embedding = "model.embed_tokens.weight"
            if embedding not in source[0] and tied:
                embedding = "lm_head.weight"
            write(embedding, vocab, d)
            for i in range(layers):
                p = f"model.layers.{i}."
                write(p + "input_layernorm.weight", d)
                projections = [("q", d), ("k", head * kv), ("v", head * kv)]
                for projection, rows in projections:
                    write(p + f"self_attn.{projection}_proj.weight", rows, d)
                if bias:
                    for projection, rows in projections:
                        write(p + f"self_attn.{projection}_proj.bias", rows)
                write(p + "self_attn.o_proj.weight", d, d)
                write(p + "post_attention_layernorm.weight", d)
                write(p + "mlp.gate_proj.weight", h, d)
                write(p + "mlp.up_proj.weight", h, d)
                write(p + "mlp.down_proj.weight", d, h)
            write("model.norm.weight", d)
            if not tied:
                write("lm_head.weight", vocab, d)
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    folder = args.directory or ROOT / "models" / "cache" / args.model
    folder.mkdir(parents=True, exist_ok=True)
    fetch(args.model, folder)
    convert(folder)


if __name__ == "__main__":
    main()
