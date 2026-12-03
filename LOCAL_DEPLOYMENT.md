# Local Pythia-70M deployment

The experiments used Windows 11 x64, Python 3.12.14, PyTorch 2.13.0+cu130, Transformers 5.18.0 and an NVIDIA GeForce RTX 5060 Laptop GPU. The sample CLI can also run on CPU with FP32.

## Prepare the runtime and model

From the repository root in PowerShell, run the following in an active Python 3.12 virtual environment. For CPU or a different GPU, install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) before installing the repository requirements.

```powershell
python -m pip install 'torch==2.13.0' --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
hf download EleutherAI/pythia-70m config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors --revision a39f36b --local-dir out/pythia-70m-a39f36b
```

The pinned [EleutherAI checkpoint](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b) contains 70,426,624 parameters. Its weights occupy 166,029,852 bytes (158.34 MiB). The default loader verifies the SHA-256 below, reads local safetensors and tokenizer files, and disables remote model code. Downloads are needed during setup. Inference can run offline.

```text
ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15
```

## Run and choose switches

```powershell
python -X utf8 sample.py --device cpu --cache paged --prompt "The history of mathematics begins" --max-new-tokens 8 --json
python -X utf8 sample.py --device cuda --cache dynamic --prompt "The history of mathematics begins" --max-new-tokens 8 --json
```

On a supported CUDA GPU the CLI selects BF16 automatically. Prompts and generated tokens share a 2,048-token context limit. The default `paged` mode uses contiguous page views. `dynamic` uses the ordinary growing cache, and `none` recomputes the prefix.

To use the evaluated RMSNorm + GQA weights, first prepare a derived checkpoint via [controlled continued training](PYTHIA_EXPERIMENTS.md#reproduce-the-experiments). Pass both architectural switches and the corresponding checkpoint.

```powershell
python -X utf8 sample.py --norm rmsnorm --n-kv-head 4 --cache paged --checkpoint out/pythia-experiments/wiki_full_rmsnorm_gqa4_s1337.safetensors --prompt "The history of mathematics begins" --max-new-tokens 8 --json
```

The JSON output separates weight-loading time from generation time. For controlled timing and GPU memory comparisons, use the [benchmark scripts](PYTHIA_EXPERIMENTS.md#reproduce-the-experiments). Third-party weights and downloaded corpora live under the Git-ignored `out/` directory.
