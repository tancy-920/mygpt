"""Shared provenance and Tiny Shakespeare inputs for Pythia experiments."""

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import torch
import transformers

from pythia_local import MODEL_DIR, MODEL_ID, MODEL_REVISION, WEIGHTS_SHA256, load_local_pythia, weight_file


TEXT = Path(__file__).resolve().parent / "data" / "tinyshakespeare" / "input.txt"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prohibit_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
        raise RuntimeError(f"Network disabled during experiment: {event}")


def offline_cuda():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    sys.addaudithook(prohibit_network)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("These experimental presets require CUDA with BF16 support.")


def load_pinned_model(dtype):
    weights = weight_file(MODEL_DIR)
    digest = sha256(weights)
    if digest != WEIGHTS_SHA256:
        raise ValueError("Official Pythia checkpoint SHA-256 mismatch.")
    model, tokenizer = load_local_pythia(MODEL_DIR, "cuda", dtype)
    return model, tokenizer, {
        "model": MODEL_ID, "revision": MODEL_REVISION, "weight_sha256": digest,
        "weight_bytes": weights.stat().st_size, "config_sha256": sha256(MODEL_DIR / "config.json"),
        "tokenizer_sha256": sha256(MODEL_DIR / "tokenizer.json"),
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "attention": "sdpa", "network": "offline flags, local-only load, Python socket audit guard",
    }


def shakespeare_tokens(tokenizer):
    text = TEXT.read_text(encoding="utf-8")
    # Match mygpt's contiguous split before tokenization.
    cut = int(0.9 * len(text))
    train = torch.tensor(tokenizer.encode(text[:cut], add_special_tokens=False, verbose=False), dtype=torch.long)
    validation = torch.tensor(tokenizer.encode(text[cut:], add_special_tokens=False, verbose=False), dtype=torch.long)
    return train, validation, {"corpus": "data/tinyshakespeare/input.txt", "corpus_sha256": sha256(TEXT),
                               "split_character_offset": cut, "train_tokens": len(train), "validation_tokens": len(validation)}


def load_experiment(dtype):
    model, tokenizer, metadata = load_pinned_model(dtype)
    train, validation, corpus = shakespeare_tokens(tokenizer)
    return model, train, validation, {**metadata, **corpus}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)
