"""Run a matching batch-one prefill and greedy decode through Transformers on PyTorch."""
from time import perf_counter


def measure(cfg, folder, tokens, generated, warmup, repeats, dtype):
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        folder, dtype=getattr(torch, dtype), local_files_only=True,
        attn_implementation="sdpa",
    ).eval().to("cuda")
    if cfg == "tiny":
        # Older export publishes only lm_head.weight. Explicitly restore the
        # shared parameter for Transformers versions that prefer the input key.
        from safetensors.torch import load_file
        tied = load_file(str(folder / "model.safetensors"))["lm_head.weight"]
        with torch.no_grad():
            model.get_input_embeddings().weight.copy_(tied)
    torch.cuda.synchronize()
    load_ms = (perf_counter() - start) * 1000
    prompt = torch.tensor([tokens], dtype=torch.long)
    trials = []
    first = []
    with torch.inference_mode():
        for run in range(-warmup, repeats):
            steps = []
            sequence = []
            start = perf_counter()
            result = model(prompt.to("cuda"), use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            prefill = (perf_counter() - start) * 1000
            token = result.logits[0, -1].argmax()
            sequence.append(int(token.item()))
            ttft = (perf_counter() - start) * 1000
            for _ in range(generated - 1):
                start = perf_counter()
                result = model(token.view(1, 1), past_key_values=result.past_key_values,
                               use_cache=True, logits_to_keep=1)
                token = result.logits[0, -1].argmax()
                sequence.append(int(token.item()))
                steps.append((perf_counter() - start) * 1000)
            if run == 0:
                first = sequence
            if run >= 0:
                trials.append({"prefill_ms": prefill, "ttft_ms": ttft,
                               "decode_ms": sum(steps), "decode_steps_ms": steps})
            del result
    return {"load_ms": load_ms, "allocated_bytes": torch.cuda.memory_allocated(),
            "peak_bytes": torch.cuda.max_memory_allocated(), "trials": trials,
            "generated": first, "torch": torch.__version__,
            "memory_accounting": "torch.cuda.max_memory_allocated",
            "selection": "GPU argmax with scalar transfer"}
