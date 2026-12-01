"""Local text CLI. The subprocess owns inference and generation."""
import argparse
import json
from pathlib import Path
import subprocess

from prepare import MODELS, ROOT


def tokenizer(folder):
    if (folder / "tokenizer.json").is_file():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        return lambda text: tok.encode(text).ids, tok.decode
    import sentencepiece
    tok = sentencepiece.SentencePieceProcessor(model_file=str(folder / "tokenizer.model"))
    return lambda text: tok.encode(text, add_bos=True), tok.decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("prompt")
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "nanoinfer")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--format", choices=("f32", "f16", "q8", "q4"), default="f32")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--kernel", choices=("naive", "tiled", "vector-quant"), default="tiled")
    parser.add_argument("--selection", choices=("host", "device"), default="host")
    parser.add_argument("--attention", choices=("classic", "online"), default="classic")
    args = parser.parse_args()
    folder = args.directory or ROOT / "models" / "cache" / args.model
    encode, decode = tokenizer(folder)
    tokens = encode(args.prompt)
    cmd = [str(args.binary.resolve()), "--model", str(folder / "model.nano"),
           "--tokens", ",".join(map(str, tokens))]
    for option in ("backend", "format", "new_tokens", "context", "temperature", "top_k", "top_p",
                   "seed", "chunk", "attention", "selection", "kernel"):
        cmd += ["--" + option.replace("_", "-"), str(getattr(args, option))]
    result = json.loads(subprocess.check_output(cmd, text=True))
    print(decode(tokens + result["tokens"]))


if __name__ == "__main__":
    main()
