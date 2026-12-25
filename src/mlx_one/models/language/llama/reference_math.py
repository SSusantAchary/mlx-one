# Copyright © 2023 Apple Inc.
# SPDX-License-Identifier: MIT
"""llama blocks ported from local mlx_lm/models/llama.py.

Source SHA256: dfb656511e6740781cd0563f7994a78b3404c199b9aebaa2fbca28a19e280891.
Only cache.update, explicit positions and MLX-One's existing paged-cache dispatch
adapt the source blocks. No reference library is imported at runtime.
See models/UPSTREAM_LICENSE and reference-source-provenance.md.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_one.models.shared.reference_math import (
    initialize_rope,
    rotary,
    scaled_dot_product_attention,
    swiglu,
)


def _metal_residual_rmsnorm_enabled() -> bool:
    import os

    return os.environ.get("MLX_ONE_METAL_RESIDUAL_RMSNORM", "0") == "1"


class Attention(nn.Module):
    def __init__(self, args: Any):
        super().__init__()

        dim = args.hidden_size
        self.n_heads = n_heads = args.num_attention_heads
        self.n_kv_heads = n_kv_heads = args.num_key_value_heads

        self.head_dim = head_dim = args.head_dim or args.hidden_size // n_heads

        self.scale = head_dim**-0.5
        if hasattr(args, "attention_bias"):
            attention_bias = args.attention_bias
        else:
            attention_bias = False

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=attention_bias)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=attention_bias)

        self.args = args
        self.rope = initialize_rope(
            self.head_dim,
            args.rope_theta,
            getattr(args, "rope_traditional", False),
            args.rope_scaling,
            args.max_position_embeddings,
        )

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        position_ids=None,
    ) -> mx.array:
        B, L, D = x.shape

        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # Prepare the queries, keys and values for the attention computation
        queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            queries = rotary(queries, self.rope, self.args, cache.offset, position_ids,
                   contiguous_positions=getattr(self, "_mlx_one_contiguous_positions", False))
            keys = rotary(keys, self.rope, self.args, cache.offset, position_ids,
                   contiguous_positions=getattr(self, "_mlx_one_contiguous_positions", False))
            if callable(getattr(cache, "attend", None)):
                output = cache.attend(
                    queries, keys, values, scale=self.scale, position_ids=position_ids
                )
                output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
                return self.o_proj(output)
            keys, values = cache.update(keys, values)
        else:
            queries = rotary(queries, self.rope, self.args, 0, position_ids,
                   contiguous_positions=getattr(self, "_mlx_one_contiguous_positions", False))
            keys = rotary(keys, self.rope, self.args, 0, position_ids,
                   contiguous_positions=getattr(self, "_mlx_one_contiguous_positions", False))

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


class MLP(nn.Module):
    def __init__(self, args: Any):
        super().__init__()

        dim = args.hidden_size
        hidden_dim = args.intermediate_size
        if hasattr(args, "mlp_bias"):
            mlp_bias = args.mlp_bias
        else:
            mlp_bias = False

        self.gate_proj = nn.Linear(dim, hidden_dim, bias=mlp_bias)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=mlp_bias)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=mlp_bias)

    def __call__(self, x) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, args: Any, use_sliding: bool = False):
        super().__init__()
        self.num_attention_heads = args.num_attention_heads
        self.hidden_size = args.hidden_size
        self.use_sliding = use_sliding
        self.self_attn = Attention(args)
        self.mlp = MLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.args = args

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        position_ids=None,
    ) -> mx.array:
        r = self.self_attn(self.input_layernorm(x), mask, cache, position_ids)
        norm = self.post_attention_layernorm
        if not self.training and _metal_residual_rmsnorm_enabled() and norm.weight is not None:
            # One fused pass returns the rounded residual sum for the final add
            # and the normalized output for the MLP. Unsupported inputs fall
            # back to the stock path inside the wrapper.
            from mlx_one.mlxboost.native import residual_rms_norm_pair

            h, normed = residual_rms_norm_pair(x, r, norm.weight, norm.eps, enabled=True)
        else:
            h = x + r
            normed = norm(h)
        return h + self.mlp(normed)
