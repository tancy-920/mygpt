# mygpt

Local inference experiments on **EleutherAI Pythia-70M**. The project measures inference time and GPU memory for KV caching, grouped-query attention (GQA), and a paged KV cache built with standard PyTorch operations. Matched continued-training runs test next-token prediction quality for GQA and RMSNorm.

## Measured results

All results below use Pythia-70M and a pinned WikiText-2 Raw split on one RTX 5060 Laptop GPU. GPU inference uses BF16. Each row names its own baseline and workload.

| Change | Matched comparison | Measured effect |
| --- | --- | --- |
| KV cache | Same RMSNorm + GQA checkpoint, cache off vs. ordinary cache. Batch 32, 32-token prompts, 479 prediction positions | **12.952 → 2.009 s end to end (6.45×)** |
| GQA | Fixed RMSNorm, 8 query heads, KV heads 8 → 4. Two seeds, 640 updates each | KV storage **18.38 → 9.19 MiB** at 1,568 tokens. WikiText-2 test loss fell **4.7% and 4.3%**. For batch 32 with 512-token prompts, decode time fell by **22.7% on average** across the two seeds. |
| RMSNorm | Fixed GQA. LayerNorm vs. RMSNorm with matched continued training | Removes mean subtraction and **6,656 bias parameters**. Test loss **6.371 → 5.277** and **6.359 → 5.279**, about **17% lower** in both seeds. |
| Paged KV cache | Ordinary cache vs. current paging. Same checkpoint, eight branches sharing 1,537 prefix tokens | **73.55 → 11.25 MiB** of KV storage and **239.40 → 203.45 MiB** peak PyTorch GPU allocation. Decode was **8.5–9.0% longer** across two runs. |

The GQA quality check scored all 60 WikiText-2 test articles per seed. With RMSNorm fixed, GQA lowered loss on all 60 in each seed. With LayerNorm fixed, the result depended on the seed. Test loss is the mean negative log-likelihood of the next token. [Per-article data](results/pythia_wikitext_gqa_quality_by_article.json)

The paged cache assigns 16-token pages as requests grow, reducing unused space from reserving the maximum context for each request. The current implementation passes contiguous pages as tensor views, concatenates separated runs, and uses PyTorch's built-in SDPA. This keeps the paging implementation free of a separate custom CUDA kernel. Shared prefixes can also reuse complete pages. With a 114-page budget and eight requests sharing a long prefix, mygpt took **1,012 ms** versus **1,294 ms** for Transformers `paged|sdpa`. At 786 pages, the Transformers path batched the requests and took **312 ms** versus **942 ms** for mygpt. [Allocation and comparison details](PYTHIA_EXPERIMENTS.md#paged-cache-allocation-and-implementation)

- [Experimental protocol and reproduction](PYTHIA_EXPERIMENTS.md)
- [Formal results JSON](results/pythia_wikitext_final.json)
- [Current paging results JSON](results/pythia_wikitext_paging_optimized.json) · [Repeat](results/pythia_wikitext_paging_optimized_repeat.json)
- [Transformers comparison JSON (BF16)](results/pythia_wikitext_native_paging_bf16.json) · [FP32 follow-up](results/pythia_wikitext_native_paging_fp32.json)

## Run locally

[Prepare the pinned model and environment](LOCAL_DEPLOYMENT.md), then run the following command.

```powershell
python -X utf8 sample.py --prompt "The history of mathematics begins" --max-new-tokens 24 --cache paged
```

Choose `--cache none`, `--cache dynamic` or `--cache paged`. The default uses the official LayerNorm and MHA weights. Select a matching derived checkpoint with `--norm rmsnorm --n-kv-head 4 --checkpoint ...` after [reproducing the continued training](PYTHIA_EXPERIMENTS.md#reproduce-the-four-main-experiments). Add `--json` for timing, GPU allocation and output token counts.

## Reproduce the benchmarks

Run the commands from the repository root in the Python 3.12 environment used above. The benchmark scripts require a CUDA GPU with BF16 support. Keep reference JSON files under `results/` and write new runs to `out/reproduced/`.

1. **Prepare the inputs.** Follow the [pinned Pythia-70M setup](LOCAL_DEPLOYMENT.md#prepare-the-runtime-and-model) and the [WikiText-2 download commands](PYTHIA_EXPERIMENTS.md#download-wikitext-2-raw). Install PyArrow as shown there.
2. **Check paging with the official weights.** Download the WikiText-2 test split and run one short request against both paging implementations. This is a quick execution check. The full BF16 and FP32 comparisons use the same stock weights and test split.

   ```powershell
   python -X utf8 bench_pythia_native_paging.py --cases single_32 --repeats 1 --out out/reproduced/native-smoke.json
   ```

   [Full paging commands and reference results](PYTHIA_EXPERIMENTS.md#reproduce-the-transformers-paging-comparison)

3. **Reproduce the four main experiments.** Download the train, validation and test splits, then run the [eight matched continued-training runs](PYTHIA_EXPERIMENTS.md#reproduce-the-four-main-experiments). Once the checkpoints exist, run the formal suite.

   ```powershell
   python -X utf8 bench_pythia_wikitext.py --metrics-dir out/reproduced/training --out out/reproduced/formal.json
   python -X utf8 evaluate_pythia_gqa_quality.py --metrics-dir out/reproduced/training --out out/reproduced/gqa-quality.json
   ```

   Compare `out/reproduced/formal.json` with the [formal results JSON](results/pythia_wikitext_final.json) and `gqa-quality.json` with the [per-article reference](results/pythia_wikitext_gqa_quality_by_article.json). Use the [current paging commands](PYTHIA_EXPERIMENTS.md#reproduce-the-current-paged-cache) for the README's 8-branch paging measurements and compare against the [first run](results/pythia_wikitext_paging_optimized.json) and [repeat](results/pythia_wikitext_paging_optimized_repeat.json).

## Project history

[Original character-level GPT experiments](https://github.com/tancy-920/mygpt/blob/eb6a5021ef8e647a6b263aa04ad11cf806bc491b/README.md) are available with their original benchmarks and documentation. Use `sample.py --run_name base` to select a trained character-model checkpoint.
