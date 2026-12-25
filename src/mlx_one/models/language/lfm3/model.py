"""Native Liquid LFM3. Adapted for mlx-one caches, logits and hidden-state taps.

Copyright 2026 The HuggingFace Team. All rights reserved.
SPDX-License-Identifier: Apache-2.0
See UPSTREAM.md for the MLX-VLM reference.
"""

import mlx.core as mx
import mlx.nn as nn

from mlx_one.core.outputs import ModelOutput
from mlx_one.models.language.lfm2.model import Lfm2ForCausalLM
from mlx_one.models.language.lfm2.reference_math import MLP, ShortConv
from mlx_one.models.shared.reference_math import attention_mask as causal_mask
from mlx_one.models.shared.reference_math import scaled_dot_product_attention
from mlx_one.ops.logits import project_logits


class GatedAttention(nn.Module):
    def __init__(self, config, kind):
        super().__init__()
        dim, heads, kv = config.hidden_size, config.num_attention_heads, config.num_key_value_heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, heads, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.norm_eps)
        params = config.rope_parameters[kind]
        self.theta = params["rope_theta"]
        self.pairs = int(self.head_dim * params.get("partial_rotary_factor", 1)) // 2

    def rotate(self, x, positions):
        # Partial RoPE retains the original half-head spacing and frequency denominator.
        freq = self.theta ** (-2 * mx.arange(self.pairs, dtype=mx.float32) / self.head_dim)
        angles = positions[..., None].astype(mx.float32) * mx.pad(
            freq, [(0, self.head_dim // 2 - self.pairs)]
        )
        angles = mx.concatenate([angles, angles], axis=-1)[:, None]
        a, b = mx.split(x, 2, axis=-1)
        return x * mx.cos(angles).astype(x.dtype) + mx.concatenate([-b, a], axis=-1) * mx.sin(
            angles
        ).astype(x.dtype)

    def __call__(self, x, mask, cache, positions):
        batch, length, dim = x.shape

        def split_heads(y):
            return y.reshape(batch, length, -1, self.head_dim).transpose(0, 2, 1, 3)

        q = self.rotate(self.q_norm(split_heads(self.q_proj(x))), positions)
        k = self.rotate(self.k_norm(split_heads(self.k_proj(x))), positions)
        v = split_heads(self.v_proj(x))
        if callable(getattr(cache, "attend", None)):
            y = cache.attend(q, k, v, scale=self.head_dim**-0.5, position_ids=positions)
        else:
            if cache is not None:
                k, v = cache.update(k, v)
            y = scaled_dot_product_attention(
                q, k, v, cache=cache, mask=mask, scale=self.head_dim**-0.5
            )
        y = y.transpose(0, 2, 1, 3) * mx.sigmoid(self.gate_proj(x))[..., None]
        return self.o_proj(y.reshape(batch, length, dim))


class Block(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.layer_type = config.layer_types[index]
        self.is_attention_layer = self.layer_type != "conv"
        if self.is_attention_layer:
            self.self_attn = GatedAttention(config, self.layer_type)
        else:
            self.conv = ShortConv(config, index)
        self.feed_forward = MLP(config.hidden_size, config.intermediate_size, 1, False, None)
        self.operator_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        if config.use_sandwich_norm:
            self.post_operator_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
            self.post_ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)

    def __call__(self, x, cache, mask, positions):
        h = self.operator_norm(x)
        h = (
            self.self_attn(h, mask, cache, positions)
            if self.is_attention_layer
            else (self.conv(h, mask, cache))
        )
        x = x + (self.post_operator_norm(h) if hasattr(self, "post_operator_norm") else h)
        h = self.feed_forward(self.ffn_norm(x))
        return x + (self.post_ffn_norm(h) if hasattr(self, "post_ffn_norm") else h)


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [Block(config, i) for i in range(config.num_hidden_layers)]
        self.embedding_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)


class Lfm3ForCausalLM(Lfm2ForCausalLM):
    """Reuse the LFM2 hybrid cache layout with the LFM3 operator stack."""

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.model = Decoder(config)

    def __call__(
        self,
        input_ids,
        *,
        cache=None,
        input_embeddings=None,
        attention_mask=None,
        position_ids=None,
        output_hidden_states=False,
        logits_mode=None,
        taps=(),
    ):
        if (input_ids is None) == (input_embeddings is None):
            raise ValueError("provide exactly one of input_ids or input_embeddings")
        x = self.model.embed_tokens(input_ids) if input_embeddings is None else input_embeddings
        entries = cache if cache is not None else (None,) * len(self.model.layers)
        if taps and (
            output_hidden_states
            or tuple(sorted(set(taps))) != taps
            or taps[0] < 0
            or taps[-1] >= len(self.model.layers)
        ):
            raise ValueError("expected distinct ordered LFM3 taps or full hidden states")
        states = [] if output_hidden_states or taps else None
        for index, (layer, entry) in enumerate(zip(self.model.layers, entries, strict=True)):
            if layer.is_attention_layer:
                offset = entry.offset if entry is not None else 0
                window = (
                    self.config.sliding_window if layer.layer_type == "sliding_attention" else None
                )
                mask = (
                    None
                    if callable(getattr(entry, "attend", None))
                    else causal_mask(x.shape[1], offset, padding=attention_mask, window=window)
                )
                positions = position_ids
                if positions is None:
                    positions = (mx.arange(x.shape[1]) + offset)[None]
                elif positions.ndim == 1:
                    positions = positions[None]
            else:
                mask = None if attention_mask is None else attention_mask[:, -x.shape[1] :]
                positions = None
            if states is not None and output_hidden_states:
                states.append(x)
            x = layer(x, entry, mask, positions)
            if index in taps and not output_hidden_states:
                states.append(x)
        hidden = self.model.embedding_norm(x)
        if output_hidden_states:
            states.append(hidden)
        logits = project_logits(
            hidden, self.model.embed_tokens.as_linear, logits_mode, attention_mask=attention_mask
        )
        return ModelOutput(
            logits, hidden, cache=cache, hidden_states=tuple(states) if states is not None else None
        )
