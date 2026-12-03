"""Run the pinned Pythia checkpoint locally with ordinary or paged KV caching."""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer

from paged_kv import PagedKVCache, RunPagedKVCache, blocks_needed


MODEL_ID = "EleutherAI/pythia-70m"
MODEL_REVISION = "a39f36b"
MODEL_DIR = Path(__file__).resolve().parent / "out" / f"pythia-70m-{MODEL_REVISION}"
WEIGHTS_SHA256 = "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"
PAGE_SIZE = 16


def weight_file(model_dir):
    model_dir = Path(model_dir).resolve()
    required = ("config.json", "tokenizer.json", "model.safetensors")
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise ValueError(f"本地权重目录 {model_dir} 缺少文件：{', '.join(missing)}。请查看 LOCAL_DEPLOYMENT.md。")
    return model_dir / "model.safetensors"


def load_local_pythia(model_dir, device, dtype):
    weights = weight_file(model_dir)
    options = dict(local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(weights.parent, dtype=dtype, use_safetensors=True,
                                               attn_implementation="sdpa", **options).to(device).eval()
    if model.config.model_type != "gpt_neox":
        raise ValueError("此本地入口需要 Pythia 使用的 GPT-NeoX 架构。")
    tokenizer = AutoTokenizer.from_pretrained(weights.parent, **options)
    return model, tokenizer


def model_dimensions(model):
    config = model.config
    heads = getattr(model.gpt_neox.layers[0].attention, "kv_heads", config.num_attention_heads)
    return config.num_hidden_layers, heads, config.hidden_size // config.num_attention_heads


def make_page_pool(model, page_count, *, reuse_page_views=True, coalesce_runs=False):
    pool_type = RunPagedKVCache if coalesce_runs else PagedKVCache
    return pool_type(*model_dimensions(model), block_tokens=PAGE_SIZE, num_blocks=page_count,
                     dtype=model.dtype, device=model.device, reuse_page_views=reuse_page_views)


class PageBackedLayer(DynamicLayer):
    """Expose each layer's historical pages to one GPT-NeoX forward pass."""

    def __init__(self, pool, sequence, layer_idx, past_length):
        super().__init__()
        self.pool = pool
        self.sequence = sequence
        self.layer_idx = layer_idx
        self.past_length = past_length

    def get_seq_length(self):
        return super().get_seq_length() if self.is_initialized else self.past_length

    def update(self, key_states, value_states, *args, **kwargs):
        if self.is_initialized:
            raise RuntimeError("A page-backed layer is created for one forward pass")
        self.keys, self.values = self.pool.concat_layer(self.sequence, self.layer_idx, key_states, value_states)
        self.dtype, self.device = self.keys.dtype, self.keys.device
        self.is_initialized = True
        return self.keys, self.values


def model_cache(model, pool, sequence, single_concat):
    if single_concat:
        past_length = pool.sequence_length(sequence)
        if not past_length:
            return None
        return Cache(layers=[PageBackedLayer(pool, sequence, i, past_length) for i in range(pool.n_layer)])

    history = pool.gather_all(sequence)
    return DynamicCache(history, config=model.config) if history else None


def paged_step(model, pool, sequence, ids, single_concat):
    # GPT-NeoX uses the cache length to build positions and its causal mask.
    past = model_cache(model, pool, sequence, single_concat)
    output = model(ids, past_key_values=past, use_cache=True, logits_to_keep=1)
    return output.logits, [(layer.keys, layer.values) for layer in output.past_key_values.layers]


class PageDecodeLayer(DynamicLayer):
    """Write one token to its reserved position and expose its complete attention history."""

    def __init__(self, pool, layer, reservation):
        super().__init__()
        self.pool, self.layer = pool, layer
        self.past_length, self.position, self.spans = reservation

    def get_seq_length(self):
        return self.past_length + int(self.is_initialized)

    def update(self, key_states, value_states, *args, **kwargs):
        if self.is_initialized or key_states.shape[2] != 1:
            raise RuntimeError("PageDecodeLayer expects one update of one token")
        result = self.pool.write_layer(self.layer, self.position, self.spans, key_states, value_states)
        self.is_initialized = True
        return result


def paged_forward(model, pool, sequence, ids):
    if isinstance(pool, RunPagedKVCache) and ids.shape[1] == 1 and pool.sequence_length(sequence):
        with pool.reserve_token(sequence) as reservation:
            cache = Cache(layers=[PageDecodeLayer(pool, layer, reservation) for layer in range(pool.n_layer)])
            logits = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
            if not all(layer.is_initialized for layer in cache.layers):
                raise RuntimeError("The model did not update every page-cache layer")
        return logits
    logits, kv = paged_step(model, pool, sequence, ids, single_concat=True)
    pool.append_all(sequence, kv, ids.shape[1])
    return logits


@torch.inference_mode()
def generate_local(model, input_ids, max_new_tokens, cache_mode, temperature=0.0, top_k=40):
    prompt_length = input_ids.size(1)
    if not prompt_length or input_ids.size(0) != 1:
        raise ValueError("请输入一条非空提示。")
    if max_new_tokens < 1 or prompt_length + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError(f"输入已用 {prompt_length} token，输入与输出合计上限为 {model.config.max_position_embeddings} token。")

    pool = (make_page_pool(model, blocks_needed(prompt_length + max_new_tokens - 1, PAGE_SIZE), coalesce_runs=True)
            if cache_mode == "paged" else None)
    full = current = input_ids
    past = None
    generated = []
    eos = model.config.eos_token_id
    for _ in range(max_new_tokens):
        if pool is not None:
            logits = paged_forward(model, pool, 0, current)
        else:
            ids = full if cache_mode == "none" else current
            output = model(ids, past_key_values=past, use_cache=cache_mode == "dynamic", logits_to_keep=1)
            logits, past = output.logits, output.past_key_values
        scores = logits[:, -1, :]
        if temperature == 0:
            current = scores.argmax(dim=-1, keepdim=True)
        else:
            scores = scores.float() / temperature
            if top_k:
                limit = scores.topk(min(top_k, scores.size(-1))).values[:, -1:]
                scores = scores.masked_fill(scores < limit, -torch.inf)
            current = torch.multinomial(scores.softmax(dim=-1), 1)
        token = current.item()
        generated.append(token)
        if token == eos:
            break
        if cache_mode == "none":
            full = torch.cat((full, current), dim=1)
    return generated


def main():
    parser = argparse.ArgumentParser(description="本机离线运行 Pythia-70M 文本续写")
    parser.add_argument("--prompt", default="The purpose of a local language model is")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="现有本地权重目录")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float32"), default="auto")
    parser.add_argument("--norm", choices=("layernorm", "rmsnorm"), default="layernorm")
    parser.add_argument("--n-kv-head", "--n_kv_head", type=int, dest="n_kv_head")
    parser.add_argument("--checkpoint", type=Path, help="实验生成的本地 safetensors 权重")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cache", choices=("none", "dynamic", "paged"), default="paged",
                       help="关闭缓存、普通缓存或连续页分页，默认 paged")
    modes.add_argument("--use_cache", action="store_const", const="dynamic", dest="cache", help=argparse.SUPPRESS)
    parser.add_argument("--max-new-tokens", "--gen_tokens", type=int, default=32, dest="max_new_tokens")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 时逐步选取最可能的 token")
    parser.add_argument("--top-k", "--top_k", type=int, default=40, dest="top_k")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--json", action="store_true", help="输出续写、设备和运行指标")
    args = parser.parse_args()
    if not args.prompt.strip() or args.max_new_tokens < 1 or args.top_k < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("提示不能为空，生成长度须为正，temperature 和 top-k 须为非负数。")

    has_cuda = torch.cuda.is_available()
    device = ("cuda" if has_cuda else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not has_cuda:
        parser.error("当前环境无法使用 CUDA，可改用 --device cpu。")
    has_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dtype_name = ("bfloat16" if has_bf16 else "float32") if args.dtype == "auto" else args.dtype
    if dtype_name == "bfloat16" and not has_bf16:
        parser.error("当前设备请选择 --dtype float32。")

    torch.manual_seed(args.seed)
    try:
        weights = weight_file(args.model_dir)
        if weights.parent == MODEL_DIR:
            with weights.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHTS_SHA256:
                    raise ValueError("默认 Pythia 权重的 SHA-256 与已验证版本不一致。")
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        model, tokenizer = load_local_pythia(weights.parent, device, getattr(torch, dtype_name))
        if args.norm != "layernorm" or args.n_kv_head is not None or args.checkpoint is not None:
            from pythia_variants import convert_pythia

            convert_pythia(model, args.norm, args.n_kv_head, args.checkpoint).eval()
        if device == "cuda":
            torch.cuda.synchronize()
        load_seconds = perf_counter() - start
        load_peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        inputs = tokenizer(args.prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        token_ids = generate_local(model, inputs, args.max_new_tokens, args.cache, args.temperature, args.top_k)
        if device == "cuda":
            torch.cuda.synchronize()
        generate_seconds = perf_counter() - start
    except (OSError, ValueError) as error:
        parser.error(str(error))

    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    continuation = tokenizer.decode(token_ids, skip_special_tokens=True)
    if args.json:
        active_weights = args.checkpoint.resolve() if args.checkpoint else weights
        result = {
            "model": MODEL_ID if weights.parent == MODEL_DIR else weights.parent.name,
            "revision": MODEL_REVISION if weights.parent == MODEL_DIR else None,
            "parameter_count": model.num_parameters(), "weight_bytes": active_weights.stat().st_size,
            "base_weight_bytes": weights.stat().st_size,
            "device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "python": platform.python_version(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "dtype": dtype_name,
            "attention": model.config._attn_implementation, "cache": args.cache,
            "norm": args.norm, "query_heads": model.config.num_attention_heads, "kv_heads": model_dimensions(model)[1],
            "checkpoint": str(active_weights) if args.checkpoint else None,
            "page_size_tokens": PAGE_SIZE if args.cache == "paged" else None,
            "page_layout": "contiguous_runs" if args.cache == "paged" else None,
            "prompt_tokens": inputs.size(1), "max_new_tokens": args.max_new_tokens,
            "generated_tokens": len(token_ids), "ended_by_eos": token_ids[-1] == model.config.eos_token_id,
            "load_seconds": load_seconds,
            "generate_seconds": generate_seconds, "load_peak_mib": load_peak / 2**20 if load_peak is not None else None,
            "generation_peak_mib": peak / 2**20 if peak is not None else None,
            "continuation": continuation, "token_ids": token_ids,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Pythia-70M | {device} | {dtype_name} | 缓存 {args.cache}")
        print(args.prompt + continuation)
