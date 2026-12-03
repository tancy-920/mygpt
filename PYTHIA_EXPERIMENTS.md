# Pythia-70M inference experiments

All runs start from the official EleutherAI Pythia-70M checkpoint at revision `a39f36b`. The benchmark machine used an RTX 5060 Laptop GPU, PyTorch 2.13.0+cu130, Transformers 5.18.0 and BF16 inference unless specified. Both attention paths use PyTorch scaled dot-product attention (SDPA). The new cache uses standard PyTorch tensor operations.

## Matched checkpoints and quality

The dataset is [WikiText-2 Raw at a fixed revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). Four configurations were continued for 640 steps on the 600 training articles, using 327,680 target tokens per run. Within each seed, the batch positions, optimizer and learning rate were matched. The official test split provided 285,910 scored next-token positions across 60 articles. The JSON retains the historical field name `validation_ppl` for these scores.

| Test perplexity | LayerNorm + MHA | RMSNorm + MHA | LayerNorm + GQA | RMSNorm + GQA |
| --- | ---: | ---: | ---: | ---: |
| Seed 1337 | 465.42 | 254.00 | 584.67 | 195.69 |
| Seed 2026 | 628.22 | 248.35 | 577.56 | 196.19 |

RMSNorm reduced test perplexity by 45.4% and 60.5% under MHA. Adding GQA in the RMSNorm configuration reduced it by a further 23.0% and 21.0%. With LayerNorm, the direction of the GQA perplexity change depended on the seed. These scores measure the effect of the configuration under this continued-training setup. [Raw JSON, `structure[].quality`](results/pythia_wikitext_final.json)

## Inference comparisons

### GQA and incremental caching

GQA assigns multiple query heads to one KV head. With RMSNorm fixed, moving from 8 to 4 KV heads reduced stored K/V for one sequence with 1,568 cached tokens from 18.38 to 9.19 MiB. For a batch of 32 requests with 512-token prompts, median decode time fell from 174.91 to 141.71 ms at seed 1337 and from 174.90 to 128.81 ms at seed 2026. The relative PyTorch allocation peak for that batch moved from 384.16 to 288.16 MiB for both seeds. The same GQA change added about 7 ms to decode in the single long-request check. [Raw JSON, `structure[].performance`](results/pythia_wikitext_final.json)

Incremental caching used the same seed-1337 RMSNorm + GQA checkpoint in both modes. For 32 requests with a 32-token prompt, the fixed-input workload measured 479 prediction positions, including the prediction from prefill and 478 incremental decode steps. Median end-to-end time fell from 12.952 to 2.009 s. In the separate FP32 fixed-input check, all 17 top predictions matched and the maximum absolute logit difference was 0.00232. In the BF16 single request check, 32 of 33 top predictions matched. [Raw JSON, `kv_batch`, `kv_fp32_equivalence` and `single_request`](results/pythia_wikitext_final.json)

### Current paged cache vs. ordinary cache

The same seed-1337 RMSNorm + GQA checkpoint processed eight serially interleaved branches with a 1,537-token shared prefix and 32 decode steps per branch. The current implementation writes fresh contiguous prompt pages in bulk. During decode it reads contiguous history through views and concatenates K and V once each when history spans separated runs.

| Mode | Decode, first run | Decode, repeat | KV storage | Peak PyTorch allocation |
| --- | ---: | ---: | ---: | ---: |
| Ordinary cache | 797.06 ms | 797.23 ms | 73.55 MiB | 239.40 MiB |
| Previous paging | 1,023.25 ms | 1,008.90 ms | 11.25 MiB | 203.45 MiB |
| Current paging | 868.68 ms | 865.35 ms | 11.25 MiB | 203.45 MiB |

The current implementation saved 84.7% of KV storage and about 15% of peak allocation in this workload. Its decode time was 8.5–9.0% above ordinary caching. The predicted scores were bitwise identical to ordinary caching across 485 positions in five fixed-input workloads. The earlier formal run's paging row uses the older implementation. [Current JSON](results/pythia_wikitext_paging_optimized.json) · [Repeat JSON](results/pythia_wikitext_paging_optimized_repeat.json)

### Current paged cache vs. Transformers paged SDPA

This comparison uses stock LayerNorm + MHA weights, equal 16-token data pages, and greedy generation of 32 tokens per request. mygpt uses per-request forwards, while Transformers uses its continuous-batching scheduler. CUDA Graph and asynchronous batching are disabled. The native scheduler's cache safety margin is set to zero for the fixed budgets. Each backend and case runs in a separate process. The first-call scenario includes paging setup and worker startup/shutdown, with model loading excluded. The shared-prefix scenario preloads a 1,536-token prefix on both sides and times requests against that cache.

| Workload, BF16 | mygpt median | Transformers median | Peak MiB, mygpt / Transformers |
| --- | ---: | ---: | ---: |
| 32-token single request, first call | 282.26 ms | 713.09 ms | 169.96 / 202.14 |
| 32-token single request, resident | 124.82 ms | 163.84 ms | 169.96 / 170.14 |
| 1,536-token single request, resident | 245.31 ms | 158.31 ms | 224.45 / 215.94 |
| Four independent requests, 32–1,024 tokens | 631.54 ms | 173.98 ms | 214.01 / 222.40 |
| Eight requests sharing a prefix, 114 pages | 1,012.04 ms | 1,293.65 ms | 192.85 / 204.61 |
| Same eight requests, 786 pages | 941.79 ms | 311.85 ms | 319.47 / 395.06 |

The Transformers path reused all 1,536 prefix tokens per branch in both page budgets. With 114 pages it could read at most 1,824 KV tokens per batch, below the amount needed for two long histories. The larger budget allows it to batch several histories. The mygpt long-single-request measurements ranged from 113.2 to 248.3 ms. In BF16 the single requests and 114-page sharing case produced identical output tokens. The mixed-request and 786-page cases differed in BF16. In the FP32 follow-up, all 20 requests across the three multi-request cases produced identical tokens. [BF16 JSON](results/pythia_wikitext_native_paging_bf16.json) · [FP32 JSON](results/pythia_wikitext_native_paging_fp32.json) · [Transformers continuous batching](https://github.com/huggingface/transformers/blob/main/docs/source/en/continuous_batching.md)

## Reproduce the experiments

[Prepare the Python 3.12 environment and pinned model](LOCAL_DEPLOYMENT.md#prepare-the-runtime-and-model) first. Run these commands from the repository root with a CUDA GPU that supports BF16.

### Download WikiText-2 Raw

Install PyArrow and download the fixed Parquet files. Keep all three splits for the four main experiments. Set `$splits` to `@('test')` for the stock-weight paging comparison alone. The loader verifies each downloaded split's SHA-256.

```powershell
python -m pip install pyarrow==25.0.1
$revision = 'b08601e04326c79dfdd32d625aee71d232d685c3'
$folder = 'out/wikitext-2-raw-v1'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$splits = @('train', 'validation', 'test')
foreach ($split in $splits) {
    $name = "$split-00000-of-00001.parquet"
    curl.exe --fail --location --output "$folder/$name" "https://huggingface.co/datasets/Salesforce/wikitext/resolve/$revision/wikitext-2-raw-v1/$name"
    if ($LASTEXITCODE -ne 0) { throw "Dataset download failed: $split" }
}
```

### Reproduce the Transformers paging comparison

Run these commands with the official checkpoint and the WikiText-2 test split. Compare with the [BF16 reference JSON](results/pythia_wikitext_native_paging_bf16.json) and the [FP32 reference JSON](results/pythia_wikitext_native_paging_fp32.json).

```powershell
python -X utf8 bench_pythia_native_paging.py --out out/reproduced/native-bf16.json
python -X utf8 bench_pythia_native_paging.py --dtype float32 --repeats 3 --cases mixed_4 shared_8 shared_8_roomy --out out/reproduced/native-fp32.json
```

### Reproduce the four main experiments

The formal suite uses eight derived checkpoints. The training command writes the checkpoints under `out/pythia-experiments` and metrics under `out/reproduced/training`. Compare the output of the formal suite with the [formal reference JSON](results/pythia_wikitext_final.json).

```powershell
foreach ($seed in 1337, 2026) {
    foreach ($variant in 'base', 'rmsnorm', 'gqa4', 'rmsnorm_gqa4') {
        $switches = switch ($variant) {
            'base' { @() }
            'rmsnorm' { '--norm', 'rmsnorm' }
            'gqa4' { '--n-kv-head', '4' }
            'rmsnorm_gqa4' { '--norm', 'rmsnorm', '--n-kv-head', '4' }
        }
        python -X utf8 train_pythia.py --dataset wikitext2 --run-name "wiki_full_${variant}_s${seed}" --seed $seed --max-steps 640 --eval-interval 320 --metrics-dir out/reproduced/training @switches
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $variant/$seed" }
    }
}
python -X utf8 bench_pythia_wikitext.py --metrics-dir out/reproduced/training --out out/reproduced/formal.json
```

### Reproduce the current paged cache

Use the seed-1337 RMSNorm + GQA checkpoint from the previous section. Compare the outputs with the [current paging reference JSON](results/pythia_wikitext_paging_optimized.json) and its [repeat](results/pythia_wikitext_paging_optimized_repeat.json).

```powershell
python -X utf8 bench_pythia.py --dataset wikitext2 --norm rmsnorm --n-kv-head 4 --checkpoint out/pythia-experiments/wiki_full_rmsnorm_gqa4_s1337.safetensors --cache dynamic paged paged-runs --lengths 32 512 1536 --out out/reproduced/paging.json
python -X utf8 bench_pythia.py --dataset wikitext2 --norm rmsnorm --n-kv-head 4 --checkpoint out/pythia-experiments/wiki_full_rmsnorm_gqa4_s1337.safetensors --cache dynamic paged paged-runs --lengths 1536 --branches 8 --out out/reproduced/paging-repeat.json
python -X utf8 -m unittest -v test_paged_runs
```
