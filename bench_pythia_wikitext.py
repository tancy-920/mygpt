"""Run the four final Pythia comparisons on the pinned WikiText-2 corpus."""

import argparse
import hashlib
from pathlib import Path
from statistics import median

import torch

from bench_pythia import compare, fixed_stream, run_workload, summarize_trials
from bench_pythia_batch import measure
from bench_pythia_factorial import VARIANTS, latency_and_cache, load_group, measure_rounds
from pythia_experiment import load_pinned_model, offline_cuda, write_json
from pythia_local import MODEL_DIR, load_local_pythia
from pythia_variants import convert_pythia
from pythia_wikitext import DATA_DIR, load_wikitext
from train_pythia import evaluate


COMBO = "rmsnorm_gqa4"


def load_variants(checkpoints, dtype):
    return {name: convert_pythia(load_local_pythia(MODEL_DIR, "cuda", dtype)[0], norm, heads,
                                 Path(checkpoints[name]["path"])).eval() for name, (norm, heads) in VARIANTS.items()}


def cache_batch(model, documents):
    # Same workload sizes as mygpt. The prefill predicts the first token.
    prompt, batch, steps = 32, 32, 479
    width = prompt + steps
    examples = [doc[:width] for doc in documents if len(doc) >= width][:batch]
    if len(examples) != batch:
        raise ValueError("WikiText test split lacks enough documents for the batch workload.")
    tokens = torch.stack(examples)
    digest = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
    tokens = tokens.to(model.device)
    trials = {"none": [], "dynamic": []}
    for use_cache in (False, True):
        measure(model, tokens[:, :prompt + 8], prompt, use_cache)
    for trial in range(3):
        for use_cache in ((False, True) if trial % 2 == 0 else (True, False)):
            mode = "dynamic" if use_cache else "none"
            trials[mode].append(measure(model, tokens, prompt, use_cache))
    rows = summarize_trials(trials)
    return {"prompt_tokens": prompt, "predictions": steps, "decode_steps": steps - 1, "batch": batch,
            "token_sha256": digest, "modes": rows,
            "total_speedup": median(r["total_ms"] for r in trials["none"]) /
                             median(r["total_ms"] for r in trials["dynamic"])}


def cache_single(model, stream):
    prefix, suffix, digest = fixed_stream(stream, 1536, 1, 32, model.device)
    modes = ("none", "dynamic", "paged")
    rows = measure_rounds({mode: mode for mode in modes}, lambda mode: run_workload(model, prefix, suffix, mode)[0])
    logits = {mode: run_workload(model, prefix, suffix, mode, capture=True)[1] for mode in modes}
    return {"prefix_tokens": 1536, "branches": 1, "decode_steps": 32, "token_sha256": digest, "modes": rows,
            "logits_vs_dynamic": {mode: compare(logits["dynamic"], logits[mode]) for mode in ("none", "paged")}}


def cache_shared(model, stream):
    prefix, suffix, digest = fixed_stream(stream, 1537, 8, 32, model.device)
    modes = ("dynamic", "paged-concat", "paged")
    rows = measure_rounds({mode: mode for mode in modes}, lambda mode: run_workload(model, prefix, suffix, mode)[0])
    logits = {mode: run_workload(model, prefix, suffix, mode, capture=True)[1] for mode in modes}
    return {"prefix_tokens": 1537, "branches": 8, "decode_steps": 32, "token_sha256": digest, "modes": rows,
            "logits_vs_dynamic": {mode: compare(logits["dynamic"], logits[mode]) for mode in modes[1:]}}


def summarize(result):
    structure = []
    for run in result["structure"]:
        quality = run["quality"]
        speed = run["performance"]["batch32_512"]["modes"]
        single = run["performance"]["single_1536"]["modes"]
        structure.append({"seed": run["seed"],
                          "rms_ppl_reduction": 1 - quality["rmsnorm"]["validation_ppl"] / quality["base"]["validation_ppl"],
                          "gqa_with_rms_ppl_reduction": 1 - quality[COMBO]["validation_ppl"] / quality["rmsnorm"]["validation_ppl"],
                          "gqa_with_rms_batch_decode_reduction": 1 - speed[COMBO]["median"]["decode_ms"] / speed["rmsnorm"]["median"]["decode_ms"],
                          "gqa_with_rms_kv_reduction": 1 - single[COMBO]["median"]["kv_storage_mib"] / single["rmsnorm"]["median"]["kv_storage_mib"]})
    shared = result["shared_prefix"]["modes"]
    dynamic, paged = shared["dynamic"]["median"], shared["paged"]["median"]
    paging = {"kv_reduction": 1 - paged["kv_storage_mib"] / dynamic["kv_storage_mib"],
              "peak_reduction": 1 - paged["peak_mib"] / dynamic["peak_mib"],
              "decode_reduction_vs_old_pages": 1 - paged["decode_ms"] / shared["paged-concat"]["median"]["decode_ms"],
              "decode_change_vs_dynamic": paged["decode_ms"] / dynamic["decode_ms"] - 1}
    parity = result["kv_fp32_equivalence"]
    limits = result["acceptance"]
    return {"structure": structure, "kv_cache_total_speedup": result["kv_batch"]["total_speedup"], "paging": paging,
            "pass": {
                "rmsnorm": all(row["rms_ppl_reduction"] >= limits["rms_ppl_reduction_per_seed"] for row in structure),
                "gqa": all(row["gqa_with_rms_kv_reduction"] >= limits["gqa_kv_reduction_per_seed"]
                           and row["gqa_with_rms_batch_decode_reduction"] >= limits["gqa_batch_decode_reduction_per_seed"]
                           for row in structure),
                "kv_cache": result["kv_batch"]["total_speedup"] >= limits["kv_cache_minimum_speedup"] and parity["passed"],
                "paging": paging["kv_reduction"] >= limits["paging_minimum_kv_reduction"] and paging["peak_reduction"] > 0
                          and result["shared_prefix"]["logits_vs_dynamic"]["paged"]["logits_bitwise_equal"],
            }}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path.")
    offline_cuda()
    model, tokenizer, metadata = load_pinned_model(torch.bfloat16)
    del model
    wiki, data = load_wikitext(tokenizer, DATA_DIR, splits=("train", "validation", "test"))
    heldout = wiki["test"]
    quality_docs = [doc.to("cuda") for doc in heldout]
    timed_stream = torch.cat(heldout)
    # The serial shared-prefix test uses one actual held-out article throughout.
    article = next(doc for doc in heldout if len(doc) >= 1537 + 8 * 32)
    result = {"status": "running", "metadata": metadata, "dataset": data, "structure": [],
              "settings": {"dtype": "bfloat16", "correctness_dtype": "float32", "seeds": [1337, 2026],
                           "cache_seed": 1337, "input_split": "test", "runtime": "fixed tokens without sampling or EOS stopping",
                           "structure_cache": "dynamic", "shared_prefix_scheduler": "serial round robin"},
              "acceptance": {"rms_ppl_reduction_per_seed": 0.1, "gqa_kv_reduction_per_seed": 0.45,
                             "gqa_batch_decode_reduction_per_seed": 0.1, "kv_cache_minimum_speedup": 2,
                             "paging_minimum_kv_reduction": 0.5, "paging_peak_below_dynamic": True,
                             "paging_bitwise_logits": True}}
    write_json(args.out, result)
    for seed in (1337, 2026):
        checkpoints, controls = load_group("wikitext2", seed, metadata["weight_sha256"], args.metrics_dir)
        models = load_variants(checkpoints, torch.bfloat16)
        quality = {name: evaluate(model, quality_docs, 128, 4) for name, model in models.items()}
        timing = latency_and_cache(models, timed_stream)
        result["structure"].append({"seed": seed, "checkpoints": checkpoints, "training_controls": controls,
                                    "quality": quality, "performance": timing})
        del models
        write_json(args.out, result)
        print(f"Structure seed {seed}: " + ", ".join(f"{name} {row['validation_ppl']:.2f}"
                                                   for name, row in quality.items()), flush=True)

    checkpoint = Path(result["structure"][0]["checkpoints"][COMBO]["path"])
    result["cache_checkpoint"] = checkpoint.as_posix()
    combo = convert_pythia(load_local_pythia(MODEL_DIR, "cuda", torch.bfloat16)[0], "rmsnorm", 4, checkpoint).eval()
    result["kv_batch"] = cache_batch(combo, heldout)
    write_json(args.out, result)
    print(f"KV cache batch 32: {result['kv_batch']['total_speedup']:.2f}x", flush=True)
    result["single_request"] = cache_single(combo, article)
    result["shared_prefix"] = cache_shared(combo, article)
    del combo
    write_json(args.out, result)
    print("Paging measurements complete", flush=True)

    fp32 = convert_pythia(load_local_pythia(MODEL_DIR, "cuda", torch.float32)[0], "rmsnorm", 4, checkpoint).eval()
    prefix, suffix, digest = fixed_stream(article, 512, 1, 16, fp32.device)
    _, uncached = run_workload(fp32, prefix, suffix, "none", capture=True)
    _, cached = run_workload(fp32, prefix, suffix, "dynamic", capture=True)
    parity = compare(uncached, cached)
    result["kv_fp32_equivalence"] = {"prefix_tokens": 512, "decode_steps": 16, "token_sha256": digest,
                                    "rtol": 1e-3, "atol": 0.02, **parity,
                                    "passed": torch.allclose(uncached, cached, rtol=1e-3, atol=0.02)}
    result["summary"] = summarize(result)
    result["status"] = "complete"
    write_json(args.out, result)
    print(result["summary"]["pass"], flush=True)


if __name__ == "__main__":
    main()
