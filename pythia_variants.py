"""Convert a loaded Pythia checkpoint while retaining its GPT-NeoX backbone."""

import torch
from safetensors.torch import load_file
from torch import nn
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb


class GroupedAttention(nn.Module):
    def __init__(self, original, kv_heads):
        super().__init__()
        self.layer_idx = original.layer_idx
        self.head_size = original.head_size
        self.query_heads = original.config.num_attention_heads
        self.kv_heads = kv_heads
        self.group_size = self.query_heads // kv_heads
        self.efficient_gqa = original.query_key_value.weight.is_cuda and original.query_key_value.weight.dtype == torch.bfloat16
        self.attention_dropout = original.attention_dropout
        self.scaling = original.scaling
        self.is_causal = original.is_causal
        self.dense = original.dense
        old = original.query_key_value
        rows = (self.query_heads + 2 * kv_heads) * self.head_size
        self.query_key_value = nn.Linear(old.in_features, rows, bias=old.bias is not None,
                                         device=old.weight.device, dtype=old.weight.dtype)

        # Original GPT-NeoX rows are interleaved by head: Q0, K0, V0, Q1, K1, V1, …
        with torch.no_grad():
            self.query_key_value.weight.copy_(self._pool_rows(old.weight))
            if old.bias is not None:
                self.query_key_value.bias.copy_(self._pool_rows(old.bias))

    def _pool_rows(self, tensor):
        query, key, value = tensor.unflatten(0, (self.query_heads, 3, self.head_size)).unbind(1)
        key = key.unflatten(0, (self.kv_heads, self.group_size)).mean(dim=1, dtype=torch.float32)
        value = value.unflatten(0, (self.kv_heads, self.group_size)).mean(dim=1, dtype=torch.float32)
        return torch.cat([query, key.to(tensor.dtype), value.to(tensor.dtype)], dim=0).flatten(0, 1)

    @property
    def num_key_value_groups(self):
        # For the efficient path we arrange equal head counts before calling Transformers SDPA.
        return 1 if self.efficient_gqa else self.group_size

    def forward(self, hidden_states, attention_mask, layer_past=None, position_embeddings=None, **kwargs):
        shape = hidden_states.shape[:-1]
        projection = self.query_key_value(hidden_states)
        kv_size = self.kv_heads * self.head_size
        query, key, value = projection.split((self.query_heads * self.head_size, kv_size, kv_size), dim=-1)
        query = query.reshape(*shape, self.query_heads, self.head_size).transpose(1, 2)
        key = key.reshape(*shape, self.kv_heads, self.head_size).transpose(1, 2)
        value = value.reshape(*shape, self.kv_heads, self.head_size).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        if layer_past is not None:
            key, value = layer_past.update(key, value, self.layer_idx)
        if (self.efficient_gqa and attention_mask is None and shape[1] == 1
                and kwargs.get("position_bias") is None and not kwargs.get("output_attentions")):
            # For one token, every query in a group sees the same history. Treat queries
            # as separate rows of one KV head and disable causality within those rows.
            grouped_query = query.reshape(shape[0], self.kv_heads, self.group_size, self.head_size)
            output = nn.functional.scaled_dot_product_attention(
                grouped_query, key, value, scale=self.scaling, dropout_p=self.attention_dropout if self.training else 0.0,
            )
            return self.dense(output.reshape(*shape, -1)), None
        if self.efficient_gqa:
            # Prefill and explicit masks keep Transformers' original position semantics.
            key = repeat_kv(key, self.group_size)
            value = repeat_kv(value, self.group_size)
        output, weights = sdpa_attention_forward(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.dense(output.reshape(*shape, -1).contiguous()), weights


class PythiaRMSNorm(nn.RMSNorm):
    def forward(self, hidden_states):
        if hidden_states.is_cuda and hidden_states.dtype == self.weight.dtype == torch.bfloat16:
            return super().forward(hidden_states)
        return self.explicit_fp32(hidden_states)

    def explicit_fp32(self, hidden_states):
        return nn.functional.rms_norm(hidden_states.float(), self.normalized_shape,
                                     self.weight.float(), self.eps).to(hidden_states.dtype)


def convert_pythia(model, norm="layernorm", kv_heads=None, checkpoint=None):
    query_heads = model.config.num_attention_heads
    kv_heads = query_heads if kv_heads is None else kv_heads
    if norm not in ("layernorm", "rmsnorm") or not 0 < kv_heads <= query_heads or query_heads % kv_heads:
        raise ValueError("Choose layernorm or rmsnorm and a KV-head count dividing the query-head count.")
    if norm == "rmsnorm":
        norms = [(model.gpt_neox, "final_layer_norm")]
        for layer in model.gpt_neox.layers:
            norms.extend([(layer, "input_layernorm"), (layer, "post_attention_layernorm")])
        for owner, name in norms:
            old = getattr(owner, name)
            new = PythiaRMSNorm(old.normalized_shape, eps=old.eps, device=old.weight.device, dtype=old.weight.dtype)
            new.weight = old.weight
            setattr(owner, name, new)
    if kv_heads != query_heads:
        for layer in model.gpt_neox.layers:
            layer.attention = GroupedAttention(layer.attention, kv_heads)
    if checkpoint is not None:
        model.load_state_dict(load_file(checkpoint), strict=True)
    return model
