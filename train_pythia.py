"""Continue Pythia on the mygpt corpus under one controlled architecture change."""

import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from pythia_experiment import load_experiment, load_pinned_model, offline_cuda, sha256, write_json
from pythia_local import model_dimensions
from pythia_variants import convert_pythia
from train import get_lr


def compute_loss(model, tokens, reduction="mean"):
    logits = model(tokens[:, :-1].contiguous(), use_cache=False).logits
    return F.cross_entropy(logits.float().flatten(0, 1), tokens[:, 1:].reshape(-1), reduction=reduction)


@torch.inference_mode()
def evaluate(model, validation, block_size, batch_size):
    model.eval()
    total_nll = torch.zeros((), device=model.device, dtype=torch.float64)
    documents = (validation,) if isinstance(validation, torch.Tensor) else validation
    full_blocks, tails = [], []
    targets = sum(max(len(doc) - 1, 0) for doc in documents)
    if not targets:
        raise ValueError("Validation contains no next-token targets.")
    for doc in documents:
        full = max(len(doc) - 1, 0) // block_size
        if full:
            full_blocks.append(doc[:full * block_size + 1].unfold(0, block_size + 1, block_size))
        tail = doc[full * block_size:]
        if len(tail) > 1:
            tails.append(tail[None, :])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if full_blocks:
            for tokens in torch.cat(full_blocks).split(batch_size):
                total_nll += compute_loss(model, tokens, reduction="sum")
        for tail in tails:
            total_nll += compute_loss(model, tail, reduction="sum")
    loss = total_nll.item() / targets
    return {"validation_nll": loss, "validation_ppl": math.exp(loss), "validation_targets": targets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", "--run_name", required=True)
    parser.add_argument("--dataset", choices=("shakespeare", "wikitext2"), default="shakespeare")
    parser.add_argument("--train-token-cap", type=int, help="select whole WikiText training articles below this cap")
    parser.add_argument("--norm", choices=("layernorm", "rmsnorm"), default="layernorm")
    parser.add_argument("--n-kv-head", "--n_kv_head", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--metrics-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if (not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", "..")
            or min(args.max_steps, args.batch_size, args.block_size, args.eval_interval) < 1
            or not 0 <= args.warmup < args.max_steps or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or (args.train_token_cap is not None and (args.train_token_cap < 1 or args.dataset != "wikitext2"))):
        parser.error("Use a simple run name, positive experiment settings and 0 <= warmup < max-steps.")
    output = args.metrics_dir / f"pythia_{args.run_name}_metrics.json"
    checkpoint = Path("out") / "pythia-experiments" / f"{args.run_name}.safetensors"
    if output.exists() or checkpoint.exists():
        parser.error("Run name already exists. Use a new name to preserve earlier results.")

    offline_cuda()
    torch.manual_seed(args.seed)
    if args.dataset == "wikitext2":
        from pythia_wikitext import DATA_DIR, document_schedule, load_wikitext

        model, tokenizer, metadata = load_pinned_model(torch.float32)
        documents, corpus = load_wikitext(tokenizer, DATA_DIR, train_cap=args.train_token_cap)
        metadata.update(corpus)
        train = torch.cat(documents["train"])
        validation = [doc.to(model.device) for doc in documents["validation"]]
        schedules = document_schedule(documents["train"], args.block_size, args.max_steps, args.batch_size, args.seed)
    else:
        model, train, validation, metadata = load_experiment(torch.float32)
        validation = validation.to(model.device)
        schedules = torch.randint(len(train) - args.block_size, (args.max_steps, args.batch_size),
                                  generator=torch.Generator().manual_seed(args.seed))
    if args.block_size > model.config.max_position_embeddings or args.block_size >= len(train):
        parser.error("Block size exceeds the model context or training data.")
    convert_pythia(model, args.norm, args.n_kv_head)
    train = train.to(model.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1, fused=True)
    offsets = torch.arange(args.block_size + 1, device=model.device)
    result = {
        "schema_version": 1, "status": "running", "metadata": metadata, "settings": {**vars(args), "metrics_dir": args.metrics_dir.as_posix()},
        "query_heads": model.config.num_attention_heads, "kv_heads": model_dimensions(model)[1],
        "parameters": model.num_parameters(), "precision": "FP32 weights and AdamW, BF16 autocast",
        "optimizer": {"name": "AdamW", "weight_decay": 0.1, "betas": [0.9, 0.999], "grad_clip": 1.0},
        "train_schedule_sha256": hashlib.sha256(schedules.numpy().tobytes()).hexdigest(),
        "validation_policy": "block-stride within each document, every next-token target counted once",
        "curve": [{"step": 0, **evaluate(model, validation, args.block_size, args.batch_size)}],
        "training_steps": [],
    }
    write_json(output, result)
    step_stats = torch.zeros((args.max_steps, 2), device=model.device)
    schedules = schedules.to(model.device)
    train_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    peak = 0
    start = perf_counter()
    model.train()
    for step in range(args.max_steps):
        lr = get_lr(step, args.max_steps - 1, args.learning_rate, args.warmup)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        ids = train[schedules[step, :, None] + offsets]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = compute_loss(model, ids)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step_stats[step, 0] = loss.detach()
        step_stats[step, 1] = grad_norm
        if (step + 1) % args.eval_interval == 0 or step + 1 == args.max_steps:
            torch.cuda.synchronize()
            train_seconds += perf_counter() - start
            peak = max(peak, torch.cuda.max_memory_allocated())
            rows = step_stats[len(result["training_steps"]):step + 1].tolist()
            if not all(math.isfinite(value) for row in rows for value in row):
                result.update(status="failed", failure_step=step + 1, failure="nonfinite loss or gradient")
                write_json(output, result)
                raise RuntimeError("Training produced a nonfinite loss or gradient.")
            result["training_steps"].extend({"step": i + 1, "loss": row[0], "grad_norm": row[1],
                                             "lr": get_lr(i, args.max_steps - 1, args.learning_rate, args.warmup)}
                                            for i, row in enumerate(rows, len(result["training_steps"])))
            metrics = {"step": step + 1, "train_seconds_total": train_seconds,
                       **evaluate(model, validation, args.block_size, args.batch_size)}
            result["curve"].append(metrics)
            write_json(output, result)
            print(f"{args.run_name} step {step + 1}: validation PPL {metrics['validation_ppl']:.3f}", flush=True)
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            model.train()

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    pending = checkpoint.with_suffix(".tmp")
    save_file({name: tensor.cpu().contiguous() for name, tensor in model.state_dict().items()}, pending,
              metadata={"format": "pt", "norm": args.norm, "kv_heads": str(args.n_kv_head),
                        "base_weight_sha256": metadata["weight_sha256"]})
    pending.replace(checkpoint)
    result.update(status="complete", checkpoint=checkpoint.as_posix(), checkpoint_sha256=sha256(checkpoint),
                  train_seconds=train_seconds, train_peak_allocated_mib=peak / 2**20,
                  train_targets=args.max_steps * args.batch_size * args.block_size)
    write_json(output, result)


if __name__ == "__main__":
    main()
