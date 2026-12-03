"""Compare original and single-concat mygpt paging with native Transformers paging."""

import argparse
import gc
import hashlib
import json
import logging
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import ContinuousBatchingConfig, GenerationConfig
from transformers import __version__ as transformers_version
from paged_kv import bytes_per_block
from pythia_local import PAGE_SIZE, load_local_pythia, make_page_pool, model_cache, model_dimensions, paged_step


DECODE_TOKENS = 16


def mygpt_paged_generate(model, prompts, cache, *, single_concat):
    current = {i: torch.tensor([prompt], device=model.device) for i, prompt in enumerate(prompts)}
    tokens = {i: [] for i in current}
    for _ in range(DECODE_TOKENS):
        for sequence, ids in current.items():
            logits, kv = paged_step(model, cache, sequence, ids, single_concat)
            cache.append_all(sequence, kv, ids.size(-1))
            token = logits[:, -1].argmax(dim=-1, keepdim=True)
            tokens[sequence].append(token)
            current[sequence] = token
    result = [torch.cat(sequence, dim=1)[0].tolist() for sequence in tokens.values()]
    for sequence in current:
        cache.free(sequence)
    return result


def native_options(model, prompts, page_count):
    opts = ContinuousBatchingConfig(
        page_size=PAGE_SIZE, num_blocks=page_count,
        max_batch_tokens=max(256, sum(len(p) for p in prompts)), max_requests_per_batch=len(prompts),
        allow_block_sharing=False, use_cuda_graph=False, use_async_batching=False,
    )
    return GenerationConfig(max_new_tokens=DECODE_TOKENS, do_sample=False, pad_token_id=model.config.eos_token_id), opts


def native_paged_generate(model, prompts, page_count):
    cfg, opts = native_options(model, prompts, page_count)
    outputs = model.generate_batch(inputs=prompts, generation_config=cfg, continuous_batching_config=opts)
    return [outputs[f"req_{i}"].generated_tokens for i in range(len(prompts))]


def resident_generate(manager, prompts, repetition):
    names = [f"trial-{repetition}-{i}" for i in range(len(prompts))]
    for name, prompt in zip(names, prompts):
        manager.add_request(input_ids=prompt, request_id=name)
    outputs = {}
    for _ in prompts:
        output = manager.get_result(timeout=15)
        if output is None or output.request_id not in names or output.request_id in outputs:
            raise RuntimeError("The paged manager did not return the expected completed requests")
        outputs[output.request_id] = output.generated_tokens
    return [outputs[name] for name in names]


class CatCounter(TorchDispatchMode):
    def __init__(self):
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.cat.default:
            self.calls += 1
        return func(*args, **(kwargs or {}))


def check_single_concat(model, stream):
    model.set_attn_implementation("sdpa")
    pools = [make_page_pool(model, 12) for _ in range(2)]
    ids = torch.tensor([stream[:64]], device=model.device)
    checked = []
    for sequence, start, end in (("source", 0, 15), ("occupier", 48, 64),
                                 ("source", 15, 16), ("source", 16, 17), ("source", 17, 33),
                                 ("child", 33, 36), ("child", 36, 37)):
        if sequence == "child" and start == 33:
            for pool in pools:
                pool.fork("source", "child")
        new_ids = ids[:, start:end]
        steps = [paged_step(model, pool, sequence, new_ids, single_concat=i == 1) for i, pool in enumerate(pools)]
        if not torch.equal(steps[0][0], steps[1][0]):
            raise AssertionError(f"Logits changed for {sequence} at {start}:{end}")
        for i, pool in enumerate(pools):
            pool.append_all(sequence, steps[i][1], new_ids.size(1))
        for (old_k, old_v), (new_k, new_v) in zip(*[step[1] for step in steps]):
            if not (torch.equal(old_k, new_k) and torch.equal(old_v, new_v)):
                raise AssertionError(f"K/V changed for {sequence} at {start}:{end}")
        if pools[0].stats() != pools[1].stats() or pools[0].tables != pools[1].tables:
            raise AssertionError("Single concat changed page allocation")
        checked.append({"sequence": sequence, "new_tokens": end - start, "cached_tokens": pools[0].sequence_length(sequence)})

    counts = []
    newest = [(k[:, :, -1:], v[:, :, -1:]) for k, v in steps[0][1]]
    for i, pool in enumerate(pools):
        with CatCounter() as counter:
            past = model_cache(model, pool, "child", single_concat=i == 1)
            for layer, (key, value) in enumerate(newest):
                past.update(key, value, layer)
        counts.append(counter.calls)
    expected = 2 * pools[1].n_layer
    if counts[1] != expected or counts[0] <= expected:
        raise AssertionError(f"Unexpected K/V concatenation counts: {counts}")
    return {"bitwise_logits_and_kv": checked, "cat_calls_all_layers": dict(zip(("mygpt_gather", "mygpt_concat_once"), counts)),
            "source_physical_blocks": pools[0].tables["source"], "child_physical_blocks": pools[0].tables["child"]}


def bench(model, prompts, repeats, resident):
    page_count = sum(math.ceil((len(p) + DECODE_TOKENS) / PAGE_SIZE) for p in prompts) + 2
    layers, heads, dim = model_dimensions(model)
    pool_mib = page_count * bytes_per_block(layers, heads, PAGE_SIZE, dim, model.dtype.itemsize) / 2**20
    order = ("mygpt_gather", "mygpt_concat_once", "transformers_paged")
    rows = {name: {"wall_ms": [], "total_peak_mib": [], "extra_peak_mib": [], "before_mib": []} for name in order}
    outputs = {}

    def measure(name, execute, repetition):
        # Worker and cache objects can contain cycles. Drop completed trials
        # before reading the next baseline, outside the timed request.
        gc.collect()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result = execute()
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated()
        if len(result) != len(prompts) or any(len(tokens) != DECODE_TOKENS for tokens in result):
            raise RuntimeError(f"{name} changed the work budget: {[len(tokens) for tokens in result]}")
        if repetition == 0:
            outputs[name] = result
        else:
            if outputs[name] != result:
                rows[name].setdefault("different_output_repetitions", []).append(repetition)
            rows[name]["wall_ms"].append(elapsed)
            rows[name]["total_peak_mib"].append(peak / 2**20)
            rows[name]["extra_peak_mib"].append((peak - before) / 2**20)
            rows[name]["before_mib"].append(before / 2**20)

    if resident:
        model.set_attn_implementation("sdpa")
        cache = make_page_pool(model, page_count)
        for repetition in range(repeats + 1):
            for name in (order[:2] if repetition % 2 == 0 else order[:2][::-1]):
                measure(name, lambda: mygpt_paged_generate(model, prompts, cache, single_concat=name == order[1]), repetition)
        del cache
        model.set_attn_implementation("paged|sdpa")
        cfg, opts = native_options(model, prompts, page_count)
        with model.continuous_batching_context_manager(generation_config=cfg, continuous_batching_config=opts) as manager:
            for repetition in range(repeats + 1):
                measure(order[2], lambda: resident_generate(manager, prompts, repetition), repetition)
        del manager
    else:
        for repetition in range(repeats + 1):
            for name in (order if repetition % 2 == 0 else order[::-1]):
                if name in order[:2]:
                    model.set_attn_implementation("sdpa")
                    measure(name, lambda: mygpt_paged_generate(model, prompts, make_page_pool(model, page_count),
                                                             single_concat=name == order[1]), repetition)
                else:
                    model.set_attn_implementation("paged|sdpa")
                    measure(name, lambda: native_paged_generate(model, prompts, page_count), repetition)
    for row in rows.values():
        row["median_ms"] = median(row["wall_ms"])
        row["max_total_peak_mib"] = max(row["total_peak_mib"])
        row["max_extra_peak_mib"] = max(row["extra_peak_mib"])
    old_outputs = outputs[order[0]]
    if old_outputs != outputs[order[1]] or any(rows[name].get("different_output_repetitions") for name in order[:2]):
        raise AssertionError("Single-concat mygpt changed greedy tokens")
    return {
        "prompt_lengths": [len(p) for p in prompts], "steps_per_request": DECODE_TOKENS,
        "pages": page_count, "logical_pool_mib": pool_mib, "timing": rows,
        "matches_original": {name: [a == b for a, b in zip(old_outputs, sequence)]
                             for name, sequence in outputs.items() if name != order[0]},
        "outputs": outputs,
    }


@torch.no_grad()
def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--model", type=Path, required=True)
    args.add_argument("--repeats", type=int, default=5)
    args.add_argument("--resident", action="store_true", help="reuse pools and keep the native manager running")
    args.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args.add_argument("--mixed-only", action="store_true", help="run only the four-request workload")
    args.add_argument("--output", type=Path, default=Path("pilot_results/pythia_paging_single_concat.json"))
    options = args.parse_args()
    if options.repeats < 1:
        args.error("--repeats must be positive")
    logging.getLogger("ContinuousBatchingLogger").setLevel(logging.ERROR)
    model, tokenizer = load_local_pythia(options.model, "cuda", getattr(torch, options.dtype))
    corpus = Path(__file__).with_name("data") / "tinyshakespeare" / "input.txt"
    text = corpus.read_text(encoding="utf-8")[-48000:]
    stream = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    weights = options.model / "model.safetensors"
    with weights.open("rb") as handle:
        weights_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    result = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "transformers": transformers_version,
              "model": options.model.name, "weights_sha256": weights_hash, "dtype": options.dtype, "page_size": PAGE_SIZE,
              "repeats": options.repeats, "workload": "same tokenized TinyShakespeare excerpts, no request sharing",
              "timing_scope": ("end-to-end requests after warm-up with resident pools/manager" if options.resident
                               else "end-to-end generation after model load, including fresh KV pool and host scheduling"),
              "memory_scope": "PyTorch allocated peak, including weights, pools and temporary tensor allocations",
              "scheduling": "mygpt-style round robin vs Transformers continuous batching, both without prefix sharing",
              "single_concat_correctness": check_single_concat(model, stream),
              "cases": []}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    mixed = (32, 128, 512, 1024)
    for lengths in ([mixed] if options.mixed_only else [(32,), (512,), (1536,), mixed]):
        prompts = [stream[i * 1800:i * 1800 + length] for i, length in enumerate(lengths)]
        if tuple(map(len, prompts)) != lengths:
            raise RuntimeError("Insufficient text for the workload")
        result["cases"].append(bench(model, prompts, options.repeats, options.resident))
        options.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(lengths, {name: round(row["median_ms"], 2) for name, row in result["cases"][-1]["timing"].items()},
              result["cases"][-1]["matches_original"], flush=True)


if __name__ == "__main__":
    main()
