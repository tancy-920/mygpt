# mygpt

Local inference experiments on **EleutherAI Pythia-70M**. The project measures the effect of KV caching, grouped-query attention and a lightweight paged cache on decoding latency and GPU memory. It also evaluates RMSNorm using matched checkpoints and next-token prediction quality.

## Measured results

All results below use Pythia-70M and a pinned WikiText-2 Raw split on one RTX 5060 Laptop GPU. GPU inference uses BF16. Each row names its own baseline and workload.

| Change | Matched comparison | Measured effect |
| --- | --- | --- |
| Incremental KV cache | Same RMSNorm + GQA checkpoint, cache off vs. ordinary cache. Batch 32, 32-token prompt, 479 prediction positions | **12.952 → 2.009 s end to end (6.45×)** |
| Grouped-query attention (GQA) | RMSNorm + 8 KV heads vs. RMSNorm + 4 KV heads. Batch 32, 512-token prompts, two training seeds | **18.38 → 9.19 MiB** of KV for the 1,568-token single-sequence cache case. Batch decode was **19.0% and 26.3% shorter** |
| Paged KV cache | Ordinary cache vs. the current contiguous-page implementation. Same checkpoint, eight branches sharing 1,537 prefix tokens | **73.55 → 11.25 MiB** of KV storage and **239.40 → 203.45 MiB** peak PyTorch GPU allocation. Decode was **8.5–9.0% longer** across two runs |
| RMSNorm | LayerNorm + MHA vs. RMSNorm + MHA after matched continued training | Test perplexity **465.42 → 254.00** and **628.22 → 248.35** across the two seeds. Perplexity measures next-token prediction quality, where lower is better |

The paged cache shares complete prefix pages and reads physically contiguous pages without copying them into a new tensor. With a 114-page budget and eight requests sharing a long prefix, it took **1,012 ms** versus **1,294 ms** for Transformers `paged|sdpa`. With 786 pages, the Transformers path took **312 ms** versus **942 ms** for mygpt by batching requests together. These two-backend measurements use the stock Pythia checkpoint.

- [Experimental protocol and reproduction](PYTHIA_EXPERIMENTS.md)
- [Formal results JSON](results/pythia_wikitext_final.json)
- [Current paging results JSON](results/pythia_wikitext_paging_optimized.json) · [Repeat](results/pythia_wikitext_paging_optimized_repeat.json)
- [Transformers comparison JSON (BF16)](results/pythia_wikitext_native_paging_bf16.json) · [FP32 follow-up](results/pythia_wikitext_native_paging_fp32.json)

## Run locally

[Prepare the pinned model and environment](LOCAL_DEPLOYMENT.md), then run the following command.

```powershell
python -X utf8 sample.py --prompt "The history of mathematics begins" --max-new-tokens 24 --cache paged
```

Choose `--cache none`, `--cache dynamic` or `--cache paged`. The default uses the official LayerNorm and MHA weights. Select a matching derived checkpoint with `--norm rmsnorm --n-kv-head 4 --checkpoint ...` after [reproducing the continued training](PYTHIA_EXPERIMENTS.md#reproduce-the-experiments). Add `--json` for timing, GPU allocation and output token counts.

[Original character-level GPT experiments](https://github.com/tancy-920/mygpt/blob/eb6a5021ef8e647a6b263aa04ad11cf806bc491b/README.md) are available with their original benchmarks and documentation. Use `sample.py --run_name base` to select a trained character-model checkpoint.
