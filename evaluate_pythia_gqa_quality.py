"""Compare GQA and MHA loss per article on the pinned WikiText-2 test split."""

import argparse
import json
import math
from pathlib import Path

import torch

from bench_pythia_factorial import load_group
from bench_pythia_wikitext import load_variants
from pythia_experiment import load_pinned_model, offline_cuda, write_json
from pythia_wikitext import DATA_DIR, load_wikitext
from train_pythia import evaluate


def compare_articles(mha, gqa):
    deltas = [g - m for m, g in zip(mha["per_article_nll"], gqa["per_article_nll"], strict=True)]
    return {
        "mha_nll": mha["test_nll"],
        "gqa_nll": gqa["test_nll"],
        "mha_ppl": mha["test_ppl"],
        "gqa_ppl": gqa["test_ppl"],
        "gqa_lower_nll_articles": sum(delta < 0 for delta in deltas),
        "gqa_equal_nll_articles": sum(delta == 0 for delta in deltas),
        "gqa_higher_nll_articles": sum(delta > 0 for delta in deltas),
        "gqa_minus_mha_nll_by_article": deltas,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path.")

    offline_cuda()
    base, tokenizer, metadata = load_pinned_model(torch.bfloat16)
    del base
    docs, corpus = load_wikitext(tokenizer, DATA_DIR, splits=("test",))
    test = [article.to("cuda") for article in docs["test"]]
    sizes = [len(article) - 1 for article in test]
    targets = sum(sizes)
    reference = Path(__file__).with_name("results") / "pythia_wikitext_final.json"
    published = json.loads(reference.read_bytes())
    block_size, batch_blocks = 128, 4

    result = {
        "status": "running",
        "metadata": metadata,
        "corpus": corpus,
        "article_count": len(test),
        "target_count": targets,
        "targets_by_article": sizes,
        "dtype": "bfloat16",
        "policy": "Full official test split, evaluate each article separately, then weight NLL by token count",
        "block_size": block_size,
        "batch_blocks": batch_blocks,
        "seeds": [],
    }
    write_json(args.out, result)

    for row in published["structure"]:
        seed = row["seed"]
        checkpoints, controls = load_group("wikitext2", seed, metadata["weight_sha256"], args.metrics_dir)
        models = load_variants(checkpoints, torch.bfloat16)
        scores = {}
        for name, model in models.items():
            losses = [evaluate(model, article, block_size, batch_blocks)["validation_nll"] for article in test]
            nll = math.fsum(loss * size for loss, size in zip(losses, sizes, strict=True)) / targets
            scores[name] = {
                "per_article_nll": losses,
                "test_nll": nll,
                "test_ppl": math.exp(nll),
                "delta_nll_from_published_batched_run": nll - row["quality"][name]["validation_nll"],
            }

        comparisons = {
            "LayerNorm": compare_articles(scores["base"], scores["gqa4"]),
            "RMSNorm": compare_articles(scores["rmsnorm"], scores["rmsnorm_gqa4"]),
        }
        result["seeds"].append({
            "seed": seed, "training_controls": controls, "checkpoints": checkpoints,
            "scores": scores, "comparisons": comparisons,
        })
        write_json(args.out, result)
        print(f"Seed {seed}: " + ", ".join(
            f"{norm}: {row['mha_nll']:.3f} → {row['gqa_nll']:.3f}, "
            f"{row['gqa_lower_nll_articles']}/{len(test)} articles with lower GQA loss"
            for norm, row in comparisons.items()
        ), flush=True)
        del model, models

    result["status"] = "complete"
    write_json(args.out, result)


if __name__ == "__main__":
    main()
