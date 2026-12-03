"""Measure independent and joint RMSNorm/GQA effects with matched Pythia runs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from bench_pythia import compare, fixed_stream, profile_sdpa, run_workload, summarize_trials
from bench_pythia_batch import measure
from pythia_experiment import load_pinned_model, offline_cuda, sha256, shakespeare_tokens, write_json
from pythia_local import MODEL_DIR, load_local_pythia
from pythia_variants import convert_pythia
from pythia_wikitext import DATA_DIR, load_wikitext
from train_pythia import evaluate


VARIANTS = {"base": ("layernorm", 8), "rmsnorm": ("rmsnorm", 8),
            "gqa4": ("layernorm", 4), "rmsnorm_gqa4": ("rmsnorm", 4)}
CONTROLS = ("max_steps", "batch_size", "block_size", "learning_rate", "warmup", "seed")
WARMUPS, REPEATS, STEPS = 2, 7, 32


def load_group(corpus, seed, source_hash, metrics_dir=Path("results")):
    checkpoints, controls = {}, None
    for name, (norm, heads) in VARIANTS.items():
        run = f"{name}_long_s{seed}" if corpus == "shakespeare" else f"wiki_full_{name}_s{seed}"
        metrics_path = metrics_dir / f"pythia_{run}_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        checkpoint = Path("out/pythia-experiments") / f"{run}.safetensors"
        settings = metrics["settings"]
        provenance = metrics["metadata"]
        data_digest = provenance.get("corpus_sha256")
        if corpus == "wikitext2":
            data_digest = provenance["article_splits"]["train"]["selection_sha256"]
        common = {"training_args": {key: settings[key] for key in CONTROLS},
                  "schedule_sha256": metrics["train_schedule_sha256"],
                  "train_data_sha256": data_digest, "optimizer": metrics["optimizer"]}
        if (metrics["status"] != "complete" or metrics["checkpoint_sha256"] != sha256(checkpoint)
                or provenance["weight_sha256"] != source_hash or settings["norm"] != norm
                or settings["n_kv_head"] != heads or metrics["train_targets"] != 327680):
            raise ValueError(f"Unverified checkpoint or training controls: {metrics_path}")
        if controls is not None and common != controls:
            raise ValueError(f"Training controls differ within {corpus} seed {seed}.")
        controls = common
        checkpoints[name] = {"path": checkpoint.as_posix(), "sha256": metrics["checkpoint_sha256"],
                              "training_metrics": metrics_path.as_posix(), "parameters": metrics["parameters"],
                              "train_peak_mib": metrics["train_peak_allocated_mib"]}
    return checkpoints, controls


def measure_rounds(models, workload):
    names = list(models)
    trials = {name: [] for name in names}
    for i in range(WARMUPS + REPEATS):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            row = workload(models[name])
            if i >= WARMUPS:
                trials[name].append(row)
    return summarize_trials(trials)


def latency_and_cache(models, inputs):
    prefix, suffix, digest = fixed_stream(inputs, 1536, 1, STEPS, "cuda")
    single = measure_rounds(models, lambda model: run_workload(model, prefix, suffix, "dynamic")[0])
    input_length, batch = 512, 32
    width = input_length + STEPS + 1
    cpu_batch = inputs[:batch * width].reshape(batch, width)
    token_batch = cpu_batch.to("cuda")
    parallel = measure_rounds(models, lambda model: measure(model, token_batch, input_length, use_cache=True))

    combo = models["rmsnorm_gqa4"]
    _, ordinary = run_workload(combo, prefix, suffix, "dynamic", capture=True)
    _, paged = run_workload(combo, prefix, suffix, "paged", capture=True)
    return {"single_1536": {"prefix_tokens": 1536, "batch": 1, "token_sha256": digest, "modes": single},
            "batch32_512": {"prefix_tokens": input_length, "batch": batch, "modes": parallel,
                            "token_sha256": hashlib.sha256(cpu_batch.numpy().tobytes()).hexdigest()},
            "combo_paged_vs_dynamic": compare(ordinary, paged),
            "combo_sdpa_profile_1536": profile_sdpa(combo, prefix, suffix[0, 0])}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path.")
    offline_cuda()
    dtype = torch.bfloat16
    source, tokenizer, metadata = load_pinned_model(dtype)
    del source
    _, stream, sh_metadata = shakespeare_tokens(tokenizer)
    wiki_data, wiki_metadata = load_wikitext(tokenizer, DATA_DIR, splits=("test",))
    evaluation = {"shakespeare": (stream.to("cuda"),),
                  "wikitext2": tuple(doc.to("cuda") for doc in wiki_data["test"])}
    result = {"status": "running", "metadata": metadata,
              "settings": {"dtype": "bfloat16", "cache": "dynamic", "decode_steps": STEPS,
                           "warmups": WARMUPS, "repeats": REPEATS,
                           "memory_policy": "all four variants resident, measure extra above shared resident baseline"},
              "heldout_metadata": {"shakespeare": sh_metadata, "wikitext2": wiki_metadata}, "cohorts": []}
    write_json(args.out, result)
    for corpus, seed in (("shakespeare", 1337), ("shakespeare", 2026), ("wikitext2", 1337)):
        checkpoints, controls = load_group(corpus, seed, metadata["weight_sha256"])
        models = {name: convert_pythia(load_local_pythia(MODEL_DIR, "cuda", dtype)[0], norm, heads,
                                      Path(checkpoints[name]["path"])).eval() for name, (norm, heads) in VARIANTS.items()}
        quality = {name: evaluate(model, evaluation[corpus], 128, 4) for name, model in models.items()}
        nll = {name: row["validation_nll"] for name, row in quality.items()}
        interaction = nll["rmsnorm_gqa4"] - nll["rmsnorm"] - nll["gqa4"] + nll["base"]
        timing = latency_and_cache(models, stream)
        result["cohorts"].append({"corpus": corpus, "seed": seed, "checkpoints": checkpoints,
                                  "training_controls": controls, "quality": quality,
                                  "interaction_nll": interaction, "performance": timing})
        del models
        write_json(args.out, result)
        print(f"{corpus}/{seed}: " + ", ".join(f"{name} {row['validation_ppl']:.2f}"
                                                for name, row in quality.items()), flush=True)
    result["status"] = "complete"
    write_json(args.out, result)


if __name__ == "__main__":
    main()
