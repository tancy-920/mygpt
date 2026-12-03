"""Compare mygpt's contiguous-run cache with Transformers paged SDPA on stock Pythia."""

import argparse
import gc
import hashlib
import json
import logging
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from transformers import ContinuousBatchingConfig, GenerationConfig

from paged_kv import blocks_needed
from pythia_experiment import load_pinned_model, offline_cuda, write_json
from pythia_local import PAGE_SIZE, make_page_pool, paged_forward
from pythia_wikitext import DATA_DIR, load_wikitext


STEPS = 32
BACKENDS = ("mygpt", "transformers")
CASE_NAMES = ("single_32", "single_1536", "mixed_4", "shared_8", "shared_8_roomy", "fresh_32")


def workloads(documents):
    streams = [doc.tolist() for doc in documents if len(doc) >= 1536 + 32]
    if len(streams) < 4:
        raise ValueError("WikiText-2 test split must have four eligible articles.")
    first = streams[0]
    prefix = first[:1536]
    tails = list(dict.fromkeys(first[1536:]))[:8]
    if len(tails) != 8:
        raise ValueError("The shared workload requires eight distinct branch tokens.")
    return {
        "single_32": ([first[:32]], []),
        "single_1536": ([prefix], []),
        "mixed_4": ([doc[:length] for doc, length in zip(streams, (32, 128, 512, 1024))], []),
        "shared_8": ([prefix + [tail] for tail in tails], prefix),
    }


def local_generate(model, pool, prompts, prefix):
    current = list(prompts)
    outputs = [[] for _ in prompts]
    for seq in range(len(prompts)):
        if prefix:
            pool.fork("prefix", seq)
            current[seq] = current[seq][:, len(prefix):]
    for _ in range(STEPS):
        for seq, ids in enumerate(current):
            logits = paged_forward(model, pool, seq, ids)
            current[seq] = logits[:, -1].argmax(dim=-1, keepdim=True)
            outputs[seq].append(current[seq])
    live_pages = pool.used_blocks()
    for seq in range(len(prompts)):
        pool.free(seq)
    return torch.cat([torch.cat(tokens, dim=1) for tokens in outputs], dim=0).tolist(), live_pages


def native_generate(manager, prompts, steps):
    names = manager.add_requests(prompts, max_new_tokens=steps)
    outputs = {}
    for _ in names:
        result = manager.get_result(timeout=12)
        if result is None or result.request_id not in names or result.request_id in outputs:
            raise RuntimeError("Transformers did not return each request exactly once.")
        outputs[result.request_id] = result.generated_tokens
    return [outputs[name] for name in names]


def native_options(model, prompts, prefix, pages):
    batch_tokens = max(256, len(prefix), sum(len(prompt) - len(prefix) for prompt in prompts))
    return (
        GenerationConfig(max_new_tokens=STEPS, do_sample=False, eos_token_id=[], pad_token_id=model.config.eos_token_id),
        ContinuousBatchingConfig(
            page_size=PAGE_SIZE, num_blocks=pages, max_batch_tokens=batch_tokens,
            max_requests_per_batch=len(prompts), allow_block_sharing=bool(prefix),
            use_cuda_graph=False, use_async_batching=False, safety_margin=0.0,
        ),
    )


def measure(run):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    outputs, details = run()
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    return outputs, {
        "wall_ms": seconds * 1000, "outputs_per_second": sum(map(len, outputs)) / seconds,
        "before_bytes": before, "peak_bytes": peak, "extra_peak_bytes": peak - before, **details,
    }


def bench_local(model, prompts, prefix, pages, repeats, fresh):
    model.set_attn_implementation("sdpa")

    def make_pool():
        return make_page_pool(model, pages, coalesce_runs=True)

    def device_input(prompt):
        return torch.tensor([prompt], dtype=torch.long, device=model.device)

    pool = None if fresh else make_pool()
    if prefix:
        paged_forward(model, pool, "prefix", device_input(prefix))

    def run():
        active_pool = make_pool() if fresh else pool
        outputs, live_pages = local_generate(model, active_pool, [device_input(p) for p in prompts], prefix)
        storage = sum(t.untyped_storage().nbytes() for t in (active_pool.k_pool, active_pool.v_pool))
        return outputs, {"pool_bytes": storage, "live_pages_after_decode": live_pages}

    return collect_trials(run, prompts, repeats, warmups=0 if fresh else 1)


def bench_native(model, prompts, prefix, pages, repeats, fresh):
    model.set_attn_implementation("paged|sdpa")
    cfg, opts = native_options(model, prompts, prefix, pages)

    def options():
        return model.continuous_batching_context_manager(
            generation_config=cfg, continuous_batching_config=opts,
        )

    def run_with_manager(manager, hits):
        cache = manager.batch_processor.cache
        if model.config._attn_implementation != "paged|sdpa" or cache.num_blocks != pages:
            raise RuntimeError("Transformers changed the requested backend or page capacity.")
        hits.clear()
        outputs = native_generate(manager, prompts, STEPS)
        if prefix and (len(hits) != len(prompts) or max(hits.values()) != len(prefix)):
            raise RuntimeError(f"Transformers did not record the expected prefix reuse: {hits}")
        return outputs, {"pool_bytes": cache.cache_tensor.untyped_storage().nbytes(),
                         "max_kv_read_tokens": cache.max_tokens_read,
                         "prefix_hit_tokens": sorted(hits.values())}

    if fresh:
        def run():
            with options() as manager:
                return run_with_manager(manager, {})

        return collect_trials(run, prompts, repeats, warmups=0)

    with options() as manager:
        hits = {}
        cache = manager.batch_processor.cache
        if prefix:
            primer = native_generate(manager, [prompts[0]], 1)
            if len(primer[0]) != 1:
                raise RuntimeError("Transformers could not prime the shared prefix.")
            search = cache.search_prefix_match

            def record_hit(request_id, prompt_ids):
                matched = search(request_id, prompt_ids)
                hits[request_id] = max(matched, hits.get(request_id, 0))
                return matched

            cache.search_prefix_match = record_hit
        try:
            return collect_trials(lambda: run_with_manager(manager, hits), prompts, repeats)
        finally:
            if prefix:
                del cache.search_prefix_match


def summarize_trials(trials, responses):
    return {
        "medians": {key: median(trial[key] for trial in trials) for key in
                    ("wall_ms", "outputs_per_second", "before_bytes", "peak_bytes", "extra_peak_bytes", "pool_bytes")},
        "trials": trials, "tokens": responses[0], "all_trials_same_tokens": all(row == responses[0] for row in responses),
        "trial_tokens_if_different": {i: row for i, row in enumerate(responses, 1) if row != responses[0]},
    }


def collect_trials(run, prompts, repeats, warmups=1):
    trials, responses = [], []
    for index in range(repeats + warmups):
        gc.collect()
        outputs, metrics = measure(run)
        if len(outputs) != len(prompts) or any(len(tokens) != STEPS for tokens in outputs):
            raise RuntimeError(f"An implementation changed the generation budget: {list(map(len, outputs))}")
        if index >= warmups:
            trials.append(metrics)
            responses.append(outputs)
    return summarize_trials(trials, responses)


def compare_tokens(left, right):
    comparisons = []
    for a, b in zip(left, right, strict=True):
        differences = [i + 1 for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        comparisons.append({"identical": not differences, "first_difference": differences[0] if differences else None,
                            "equal_positions": len(a) - len(differences)})
    return comparisons


@torch.no_grad()
def worker(args, name):
    offline_cuda()
    logging.getLogger("ContinuousBatchingLogger").setLevel(logging.WARNING)
    model, tokenizer, metadata = load_pinned_model(getattr(torch, args.dtype))
    docs, corpus = load_wikitext(tokenizer, DATA_DIR, splits=("test",))
    cases = workloads(docs["test"])
    cases["fresh_32"] = cases["single_32"]
    cases["shared_8_roomy"] = cases["shared_8"]
    prompts, prefix = cases[name]
    capacity_prefix = 0 if name == "shared_8_roomy" else len(prefix)
    pages = capacity_prefix // PAGE_SIZE + sum(
        blocks_needed(len(prompt) - capacity_prefix + STEPS - 1, PAGE_SIZE) for prompt in prompts
    ) + 2
    inputs_sha256 = hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
    fresh = name == "fresh_32"
    if fresh:
        # Establish the CUDA context and warm the model without creating a paging worker.
        ids = torch.tensor([prompts[0]], device=model.device)
        model(ids, use_cache=True, logits_to_keep=1)
        del ids
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    execute = bench_local if args.backend == "mygpt" else bench_native
    data = execute(model, prompts, prefix, pages, args.repeats, fresh)
    data["before_paging_setup_bytes"] = baseline
    write_json(args.out, {
        "metadata": {**metadata, **corpus},
        "workload": {"prompt_tokens": list(map(len, prompts)), "shared_prefix_tokens": len(prefix),
                     "prompt_ids_sha256": inputs_sha256, "data_pages_per_backend": pages},
        "measurements": data,
    })


def run_isolated(args, name, backend):
    fresh = name == "fresh_32"
    trials, responses = [], []
    with TemporaryDirectory(dir=args.out.parent, prefix="paging-") as temp:
        for index in range(args.repeats if fresh else 1):
            path = Path(temp) / f"trial-{index}.json"
            command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--backend", backend,
                       "--dtype", args.dtype, "--repeats", str(1 if fresh else args.repeats),
                       "--cases", name, "--out", str(path)]
            subprocess.run(command, check=True)
            record = json.loads(path.read_text(encoding="utf-8"))
            if not fresh:
                return record
            reading = record["measurements"]
            trials.append({**reading["trials"][0], "before_paging_setup_bytes": reading["before_paging_setup_bytes"]})
            responses.append(reading["tokens"])
    record["measurements"] = summarize_trials(trials, responses)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, help=argparse.SUPPRESS)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cases", nargs="+", choices=CASE_NAMES, default=CASE_NAMES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")
    if args.backend:
        if len(args.cases) != 1 or (args.cases[0] == "fresh_32" and args.repeats != 1):
            parser.error("A worker runs one case and only one fresh trial.")
        worker(args, args.cases[0])
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "running", "dtype": args.dtype,
        "page_tokens": PAGE_SIZE, "generated_per_request": STEPS, "repeats": args.repeats,
        "resident_warmups": 1, "process_isolation": "one process per backend and case; one per fresh trial",
        "backends": {"mygpt": "contiguous-run paging, serial round robin", "transformers": "paged|sdpa, continuous batching"},
        "cases": {},
    }
    write_json(args.out, result)
    for index, name in enumerate(args.cases):
        case = {"backends": {}}
        result["cases"][name] = case
        for backend in BACKENDS[::1 if index % 2 == 0 else -1]:
            record = run_isolated(args, name, backend)
            if result.setdefault("metadata", record["metadata"]) != record["metadata"]:
                raise RuntimeError("Worker provenance differs across runs.")
            for key, value in record["workload"].items():
                if case.setdefault(key, value) != value:
                    raise RuntimeError(f"Worker workload differs for {name}: {key}")
            data = record["measurements"]
            case["backends"][backend] = data
            write_json(args.out, result)
            print(f"{name} {backend}: {data['medians']['wall_ms']:.2f} ms", flush=True)
        case["tokens_vs_mygpt"] = compare_tokens(*(case["backends"][backend]["tokens"] for backend in BACKENDS))
        write_json(args.out, result)
    result["status"] = "complete"
    write_json(args.out, result)


if __name__ == "__main__":
    main()
