"""Match mygpt's batch, prompt length and generation budget on local Pythia."""

import argparse
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from pythia_experiment import load_experiment, offline_cuda, write_json


def measure(model, tokens, prompt_length, use_cache):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    output = model(tokens[:, :prompt_length].contiguous(), use_cache=use_cache, logits_to_keep=1)
    past = output.past_key_values
    del output
    torch.cuda.synchronize()
    prefill_end = perf_counter()
    # Prefill predicts the first token. Feed the same continuation inputs in both modes.
    for end in range(prompt_length + 1, tokens.shape[1]):
        ids = tokens[:, end - 1:end] if use_cache else tokens[:, :end]
        output = model(ids.contiguous(), past_key_values=past, use_cache=use_cache, logits_to_keep=1)
        past = output.past_key_values
        del output
    torch.cuda.synchronize()
    finish = perf_counter()
    peak = torch.cuda.max_memory_allocated()
    return {"prefill_ms": (prefill_end - start) * 1000, "decode_ms": (finish - prefill_end) * 1000,
            "total_ms": (finish - start) * 1000, "peak_mib": peak / 2**20,
            "extra_peak_mib": (peak - before) / 2**20}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--batches", nargs="+", type=int, default=(1, 8, 32))
    parser.add_argument("--prompt-length", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=479)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.batches, args.prompt_length, args.new_tokens, args.repeats) < 1 or args.out.exists():
        parser.error("Use positive workload sizes and a fresh output path.")
    offline_cuda()
    model, _, validation, metadata = load_experiment(getattr(torch, args.dtype))
    width = args.prompt_length + args.new_tokens
    if width > model.config.max_position_embeddings or width * max(args.batches) > len(validation):
        parser.error("Workload exceeds the model context or available validation tokens.")
    result = {"status": "running", "schema_version": 1, "metadata": metadata,
              "settings": {**vars(args), "out": args.out.as_posix()}, "cases": [],
              "workload": "real rectangular GPU batches, fixed distinct held-out streams, one last-token LM head per step; no sampling or EOS"}
    write_json(args.out, result)
    for batch in args.batches:
        ids = validation[:batch * width].reshape(batch, width)
        tokens = ids.to(model.device)
        modes = {"none": [], "dynamic": []}
        for mode in modes:
            measure(model, tokens[:, :min(width, args.prompt_length + 8)].contiguous(),
                    args.prompt_length, use_cache=mode == "dynamic")
        for repeat in range(args.repeats):
            order = tuple(modes) if repeat % 2 == 0 else tuple(reversed(modes))
            for mode in order:
                modes[mode].append(measure(model, tokens, args.prompt_length, use_cache=mode == "dynamic"))
        record = {name: {"trials": trials, "median": {key: median(row[key] for row in trials) for key in trials[0]},
                         "min_total_ms": min(row["total_ms"] for row in trials)} for name, trials in modes.items()}
        speedup = record["none"]["median"]["total_ms"] / record["dynamic"]["median"]["total_ms"]
        result["cases"].append({"batch": batch, "token_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                                "modes": record, "median_total_speedup": speedup,
                                "min_total_speedup": record["none"]["min_total_ms"] / record["dynamic"]["min_total_ms"]})
        write_json(args.out, result)
        print(f"{args.dtype} batch={batch}: {speedup:.2f}x median end-to-end speedup", flush=True)
    result["status"] = "complete"
    write_json(args.out, result)


if __name__ == "__main__":
    main()
