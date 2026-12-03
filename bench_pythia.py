"""Benchmark Pythia cache and architecture switches on fixed token streams."""

import argparse
from copy import copy
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from bench_pythia_paging import check_single_concat
from paged_kv import blocks_needed
from pythia_experiment import load_experiment, load_pinned_model, offline_cuda, sha256, write_json
from pythia_local import MODEL_DIR, PAGE_SIZE, load_local_pythia, make_page_pool, model_dimensions, paged_forward, paged_step
from pythia_variants import convert_pythia


def fork_dynamic(cache):
    # DynamicLayer appends out of place. Initially all forks may share the prefix tensors.
    branch = copy(cache)
    branch.layers = [copy(layer) for layer in cache.layers]
    return branch


def dynamic_storage(caches):
    storage = {}
    for cache in caches.values():
        for layer in cache.layers:
            for tensor in (layer.keys, layer.values):
                block = tensor.untyped_storage()
                storage[block.data_ptr()] = block.nbytes()
    return sum(storage.values())


def run_workload(model, prefix, suffix, mode, capture=False):
    sources, steps = suffix.shape[:2]
    prefix_tokens = prefix.shape[1]
    paged = mode.startswith("paged")
    pool = None
    caches = {}
    logits_steps = []

    def step(ids, seq):
        if paged:
            if mode == "paged-runs":
                return paged_forward(model, pool, seq, ids)
            logits, layers = paged_step(model, pool, seq, ids, single_concat=mode != "paged-gather")
            pool.append_all(seq, layers, ids.shape[1])
            return logits
        output = model(ids, past_key_values=caches.get(seq), use_cache=mode == "dynamic", logits_to_keep=1)
        if mode == "dynamic":
            caches[seq] = output.past_key_values
        return output.logits

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    if paged:
        full_pages, tail = divmod(prefix_tokens, PAGE_SIZE)
        pool = make_page_pool(model, full_pages + sources * blocks_needed(tail + steps, PAGE_SIZE),
                              reuse_page_views=mode in ("paged", "paged-runs"), coalesce_runs=mode == "paged-runs")
    prefill_logits = step(prefix, 0)
    for seq in range(1, sources):
        if paged:
            pool.fork(0, seq)
        else:
            caches[seq] = fork_dynamic(caches[0])
    torch.cuda.synchronize()
    prefill_end = perf_counter()
    if capture:
        logits_steps.append(prefill_logits)
    del prefill_logits

    for offset in range(steps):
        for seq in range(sources):
            ids = suffix[seq, offset]
            if mode == "none":
                ids = torch.cat((prefix, suffix[seq, :offset + 1, 0, 0][None, :]), dim=1)
            logits = step(ids, seq)
            if capture:
                logits_steps.append(logits)
            del logits
    torch.cuda.synchronize()
    decode_end = perf_counter()
    peak = torch.cuda.max_memory_allocated()
    resident = torch.cuda.memory_allocated()
    layers, kv_heads, head_dim = model_dimensions(model)
    per_token = 2 * layers * kv_heads * head_dim * model.dtype.itemsize
    if pool:
        cache_storage = pool.k_pool.untyped_storage().nbytes() + pool.v_pool.untyped_storage().nbytes()
    else:
        cache_storage = dynamic_storage(caches)
    metrics = {
        "prefill_ms": (prefill_end - start) * 1000, "decode_ms": (decode_end - prefill_end) * 1000,
        "end_to_end_ms": (decode_end - start) * 1000,
        "decode_tokens_per_second": sources * steps / (decode_end - prefill_end),
        "before_mib": before / 2**20, "peak_mib": peak / 2**20, "extra_peak_mib": (peak - before) / 2**20,
        "extra_resident_mib": (resident - before) / 2**20,
        "kv_storage_mib": cache_storage / 2**20,
        "kv_logical_mib_without_sharing": per_token * sources * (prefix_tokens + steps) / 2**20 if mode != "none" else 0.0,
        "pages_allocated": pool.k_pool.shape[0] if pool else None,
        "pages_used": pool.used_blocks() if pool else None,
    }
    return metrics, torch.cat(logits_steps).float().cpu() if capture else None


def compare(reference, candidate):
    error = (reference - candidate).abs()
    return {"logits_bitwise_equal": torch.equal(reference, candidate),
            "max_abs_logit_delta": error.max().item(), "mean_abs_logit_delta": error.mean().item(),
            "top1_matches": (reference.argmax(dim=-1) == candidate.argmax(dim=-1)).sum().item(),
            "positions": reference.size(0)}


def summarize_trials(trials):
    return {mode: {"median": {key: median(row[key] for row in rows) if value is not None else None
                             for key, value in rows[0].items()}, "trials": rows}
            for mode, rows in trials.items()}


def fixed_stream(validation, length, count, steps, device):
    required = length + count * steps
    if required > len(validation):
        raise ValueError(f"This workload requires {required} held-out tokens, but only {len(validation)} are available.")
    tokens = validation[:required]
    prefix = tokens[:length][None, :].to(device)
    suffix = tokens[length:].reshape(count, steps, 1, 1).to(device)
    return prefix, suffix, hashlib.sha256(tokens.numpy().tobytes()).hexdigest()


def profile_sdpa(model, prefix, token):
    def record(run):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            output = run()
            torch.cuda.synchronize()
        ops = {event.key: event.count for event in profile.key_averages()
               if "scaled_dot_product" in event.key}
        return output, ops

    output, prefill = record(lambda: model(prefix, use_cache=True, logits_to_keep=1))
    _, decode = record(lambda: model(token, past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1))
    return {"prefill_count_by_op": prefill, "decode_count_by_op": decode}


def bench_trained(args, base, validation, metadata):
    specs = {"base": ("layernorm", 8), "rmsnorm": ("rmsnorm", 8), "gqa4": ("layernorm", 4)}
    models = {}
    variants = {}
    for name, (norm, heads) in specs.items():
        run_name = f"{name}_s{args.architecture_seed}"
        checkpoint = Path("out/pythia-experiments") / f"{run_name}.safetensors"
        model = base if name == "base" else load_local_pythia(MODEL_DIR, "cuda", base.dtype)[0]
        models[name] = convert_pythia(model, norm, heads, checkpoint).eval()
        variants[name] = {"norm": norm, "kv_heads": heads, "parameters": model.num_parameters(),
                          "checkpoint": checkpoint.as_posix(), "checkpoint_sha256": sha256(checkpoint)}
    order = list(specs)
    result = {"schema_version": 1, "status": "running", "metadata": metadata, "variants": variants, "cases": [],
              "settings": {"seed": args.architecture_seed, "lengths": args.lengths, "dtype": args.dtype,
                           "decode_steps": args.decode_steps, "warmups": args.warmups, "repeats": args.repeats,
                           "cache": "dynamic"},
              "memory_policy": "all three models remain resident; extra peaks subtract all model allocations"}
    write_json(args.out, result)
    for length in args.lengths:
        prefix, suffix, digest = fixed_stream(validation, length, 1, args.decode_steps, base.device)
        trials = {name: [] for name in order}
        for i in range(args.warmups + args.repeats):
            shift = i % len(order)
            for name in order[shift:] + order[:shift]:
                metrics, _ = run_workload(models[name], prefix, suffix, "dynamic")
                if i >= args.warmups:
                    trials[name].append(metrics)
        result["cases"].append({"prefix_tokens": length, "validation_stream_sha256": digest,
                                "variants": summarize_trials(trials)})
        write_json(args.out, result)
        print(f"trained prefix={length}: " + ", ".join(
            f"{name} {median(row['decode_ms'] for row in rows):.1f} ms" for name, rows in trials.items()), flush=True)
    if args.profile_sdpa:
        length = max(args.lengths)
        prefix, suffix, _ = fixed_stream(validation, length, 1, args.decode_steps, base.device)
        result["sdpa_profile"] = {"prefix_tokens": length, "variants": {
            name: profile_sdpa(model, prefix, suffix[0, 0]) for name, model in models.items()
        }}
    result["status"] = "complete"
    write_json(args.out, result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("shakespeare", "wikitext2"), default="shakespeare")
    parser.add_argument("--cache", nargs="+", choices=("none", "dynamic", "paged", "paged-runs", "paged-concat", "paged-gather"),
                        default=("none", "dynamic", "paged", "paged-gather"))
    parser.add_argument("--norm", choices=("layernorm", "rmsnorm"), default="layernorm")
    parser.add_argument("--n-kv-head", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--architecture-seed", type=int, help="compare the three saved runs for this seed in one process")
    parser.add_argument("--profile-sdpa", action="store_true", help="trace SDPA operators after the architecture benchmark")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--lengths", type=int, nargs="+", default=(32, 512, 1536))
    parser.add_argument("--shared-prefix", type=int, default=1537, help="0 disables shared-prefix cases")
    parser.add_argument("--branches", type=int, nargs="+", default=(4, 8))
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("results/pythia_cache_bench.json"))
    args = parser.parse_args()
    if (min(*args.lengths, *args.branches, args.decode_steps, args.repeats) < 1 or args.warmups < 1
            or args.shared_prefix < 0 or len(set(args.cache)) != len(args.cache) or args.out.exists()
            or (args.profile_sdpa and args.architecture_seed is None)):
        parser.error("Check positive workload sizes, unique cache modes and a fresh output file.")
    offline_cuda()
    dtype = getattr(torch, args.dtype)
    if args.dataset == "wikitext2":
        from pythia_wikitext import DATA_DIR, load_wikitext

        model, tokenizer, metadata = load_pinned_model(dtype)
        sources, corpus = load_wikitext(tokenizer, DATA_DIR, splits=("test",))
        required = max(max(args.lengths) + args.decode_steps, args.shared_prefix + max(args.branches) * args.decode_steps)
        validation = next((doc for doc in sources["test"] if len(doc) >= required), None)
        if validation is None:
            parser.error("No single WikiText test article fits the requested workloads.")
        metadata.update(corpus)
    else:
        model, _, validation, metadata = load_experiment(dtype)
    shared = args.shared_prefix if args.architecture_seed is None else 0
    if max(*args.lengths, shared) + args.decode_steps > model.config.max_position_embeddings:
        parser.error("Each context plus its continuation must fit the model context.")
    if args.architecture_seed is not None:
        if args.checkpoint or args.norm != "layernorm" or args.n_kv_head != 8:
            parser.error("Architecture comparison loads the matched checkpoints automatically.")
        bench_trained(args, model, validation, metadata)
        return
    convert_pythia(model, args.norm, args.n_kv_head, args.checkpoint).eval()

    result = {
        "schema_version": 1, "status": "running", "metadata": metadata,
        "settings": {**vars(args), "out": args.out.as_posix(),
                     "checkpoint": args.checkpoint.as_posix() if args.checkpoint else None},
        "parameters": model.num_parameters(), "query_heads": model.config.num_attention_heads,
        "kv_heads": model_dimensions(model)[1], "page_tokens": PAGE_SIZE,
        "checkpoint_sha256": sha256(args.checkpoint) if args.checkpoint else None,
        "workload_policy": "fixed validation tokens, one prefix prefill, serial round robin branches, inference mode, no EOS stopping",
        "memory_policy": "PyTorch allocated bytes on GPU, including page pool; cache storage deduplicates tensor backing allocations",
        "cases": [],
    }
    if {"paged", "paged-gather"}.issubset(args.cache):
        result["paging_regression"] = check_single_concat(model, validation[:64].tolist())
    write_json(args.out, result)
    cases = [(length, 1) for length in args.lengths]
    if args.shared_prefix:
        cases.extend((args.shared_prefix, count) for count in args.branches if count > 1)
    for length, count in cases:
        modes = [mode for mode in args.cache if count == 1 or mode != "none"]
        if not modes:
            continue
        prefix, suffix, digest = fixed_stream(validation, length, count, args.decode_steps, model.device)
        trials = {mode: [] for mode in modes}
        for i in range(args.warmups + args.repeats):
            shift = i % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                metrics, _ = run_workload(model, prefix, suffix, mode)
                if i >= args.warmups:
                    trials[mode].append(metrics)
        reference_mode = "dynamic" if "dynamic" in modes else modes[0]
        logits = {mode: run_workload(model, prefix, suffix, mode, capture=True)[1] for mode in modes}
        result["cases"].append({
            "prefix_tokens": length, "branches": count, "decode_tokens_per_branch": args.decode_steps,
            "validation_stream_sha256": digest,
            "reference": reference_mode,
            "logits_vs_reference": {mode: compare(logits[reference_mode], logits[mode]) for mode in modes},
            "modes": summarize_trials(trials),
        })
        write_json(args.out, result)
        print(f"prefix={length}, branches={count}: " + ", ".join(
            f"{name} {median(row['decode_ms'] for row in rows):.1f} ms" for name, rows in trials.items()), flush=True)
    result["status"] = "complete"
    write_json(args.out, result)


if __name__ == "__main__":
    main()
