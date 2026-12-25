"""Packed FastMetal Wan 2.1 and Wan 2.2 diffusion transformers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx

from .quant import (
    apply_rotary_emb,
    gelu_tanh,
    layer_norm,
    linear,
    rms_norm,
    scale_residual,
    scale_residual_layer_norm_scale_shift,
    silu,
    timestep_embedding,
    weight_dtype,
)


class FastMetalCrossAttention:
    def __init__(self, weights: dict[str, Any], *, dim: int, num_heads: int, eps: float = 1e-6):
        self.weights = weights
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps

    def __call__(self, x, context):
        batch = x.shape[0]
        q = linear(x, self.weights["attn2.to_q.weight"], self.weights.get("attn2.to_q.bias"))
        q = rms_norm(q, self.weights["attn2.norm_q.weight"], eps=self.eps).reshape(
            batch, -1, self.num_heads, self.head_dim
        )
        if context.shape[1] == 0:
            attended = mx.zeros_like(q)
        else:
            k = linear(
                context, self.weights["attn2.to_k.weight"], self.weights.get("attn2.to_k.bias")
            )
            k = rms_norm(k, self.weights["attn2.norm_k.weight"], eps=self.eps).reshape(
                batch, -1, self.num_heads, self.head_dim
            )
            v = linear(
                context, self.weights["attn2.to_v.weight"], self.weights.get("attn2.to_v.bias")
            ).reshape(batch, -1, self.num_heads, self.head_dim)
            attended = mx.fast.scaled_dot_product_attention(
                q.transpose(0, 2, 1, 3),
                k.transpose(0, 2, 1, 3),
                v.transpose(0, 2, 1, 3),
                scale=self.head_dim**-0.5,
            ).transpose(0, 2, 1, 3)
        attended = attended.reshape(batch, -1, self.dim)
        return linear(
            attended, self.weights["attn2.to_out.weight"], self.weights.get("attn2.to_out.bias")
        )


class FastMetalWanTransformerBlock:
    """Dense T2V Wan transformer block with packed linear weights."""

    def __init__(
        self,
        weights: dict[str, Any],
        *,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        eps: float = 1e-6,
    ):
        self.weights = weights
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps
        self.attn2 = FastMetalCrossAttention(weights, dim=dim, num_heads=num_heads, eps=eps)

    def __call__(self, hidden_states, encoder_hidden_states, temb, freqs_cis=None):
        orig_dtype = hidden_states.dtype
        e = self.weights["scale_shift_table"] + temb.astype(mx.float32)
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = mx.split(
            e, 6, axis=1
        )

        norm_hidden_states = layer_norm(hidden_states.astype(mx.float32), eps=self.eps)
        norm_hidden_states = (norm_hidden_states * (1.0 + scale_msa) + shift_msa).astype(orig_dtype)

        query = linear(
            norm_hidden_states, self.weights["to_q.weight"], self.weights.get("to_q.bias")
        )
        key = linear(norm_hidden_states, self.weights["to_k.weight"], self.weights.get("to_k.bias"))
        value = linear(
            norm_hidden_states, self.weights["to_v.weight"], self.weights.get("to_v.bias")
        )

        query = rms_norm(query, self.weights["norm_q.weight"], eps=self.eps).reshape(
            hidden_states.shape[0], -1, self.num_heads, self.head_dim
        )
        key = rms_norm(key, self.weights["norm_k.weight"], eps=self.eps).reshape(
            hidden_states.shape[0], -1, self.num_heads, self.head_dim
        )
        value = value.reshape(hidden_states.shape[0], -1, self.num_heads, self.head_dim)

        if freqs_cis is not None:
            cos, sin = freqs_cis
            query = apply_rotary_emb(query, cos, sin, is_neox_style=False)
            key = apply_rotary_emb(key, cos, sin, is_neox_style=False)

        q_bh = query.transpose(0, 2, 1, 3)
        k_bh = key.transpose(0, 2, 1, 3)
        v_bh = value.transpose(0, 2, 1, 3)
        attn_output = mx.fast.scaled_dot_product_attention(
            q_bh, k_bh, v_bh, scale=self.head_dim**-0.5
        )
        attn_output = attn_output.transpose(0, 2, 1, 3)
        attn_output = attn_output.reshape(hidden_states.shape[0], -1, self.dim)
        attn_output = linear(
            attn_output, self.weights["to_out.weight"], self.weights.get("to_out.bias")
        )

        norm_hidden_states, hidden_states = scale_residual_layer_norm_scale_shift(
            hidden_states,
            attn_output,
            gate_msa,
            0.0,
            0.0,
            weight=self.weights["self_attn_residual_norm.norm.weight"],
            bias=self.weights["self_attn_residual_norm.norm.bias"],
            eps=self.eps,
        )
        norm_hidden_states = norm_hidden_states.astype(orig_dtype)
        hidden_states = hidden_states.astype(orig_dtype)

        attn_output = self.attn2(norm_hidden_states, encoder_hidden_states)
        norm_hidden_states, hidden_states = scale_residual_layer_norm_scale_shift(
            hidden_states,
            attn_output,
            1,
            c_shift_msa,
            c_scale_msa,
            eps=self.eps,
        )
        norm_hidden_states = norm_hidden_states.astype(orig_dtype)
        hidden_states = hidden_states.astype(orig_dtype)

        ff_output = linear(
            norm_hidden_states,
            self.weights["ffn.fc_in.weight"],
            self.weights.get("ffn.fc_in.bias"),
        )
        ff_output = gelu_tanh(ff_output)
        ff_output = linear(
            ff_output,
            self.weights["ffn.fc_out.weight"],
            self.weights.get("ffn.fc_out.bias"),
        )
        hidden_states = scale_residual(hidden_states, ff_output, c_gate_msa)
        return hidden_states.astype(orig_dtype)


class FastMetalWanDiT:
    """Packed FP16/INT8 Wan 2.1 DiT forward path."""

    def __init__(
        self,
        weights: dict[str, Any],
        blocks: list[FastMetalWanTransformerBlock],
        config,
        *,
        compile: bool = False,
    ):
        self.weights = weights
        self.blocks = blocks
        self.config = config
        self.num_heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.hidden_size = self.num_heads * self.head_dim
        self.ffn_dim = config.ffn_dim
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.patch_size = config.patch_size
        self.freq_dim = config.freq_dim
        self.eps = config.eps
        self._enable_compile = compile
        self._compiled_forward: Callable[..., Any] | None = None
        self._compiled_signature: tuple | None = None

    def patch_embed(self, hidden_states):
        batch, channels, frames, height, width = hidden_states.shape
        pt, ph, pw = self.patch_size
        patch_dim = channels * pt * ph * pw
        x = hidden_states.reshape(
            batch, channels, frames // pt, pt, height // ph, ph, width // pw, pw
        )
        x = x.transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(batch, -1, patch_dim)
        return linear(
            x, self.weights["patch_embedding.weight"], self.weights.get("patch_embedding.bias")
        )

    def condition(self, timestep, encoder_hidden_states):
        t_freq = timestep_embedding(timestep, self.freq_dim).astype(
            weight_dtype(self.weights["condition_embedder.time_embedder.linear_1.weight"])
        )
        temb = linear(
            t_freq,
            self.weights["condition_embedder.time_embedder.linear_1.weight"],
            self.weights["condition_embedder.time_embedder.linear_1.bias"],
        )
        temb = silu(temb)
        temb = linear(
            temb,
            self.weights["condition_embedder.time_embedder.linear_2.weight"],
            self.weights["condition_embedder.time_embedder.linear_2.bias"],
        )
        timestep_proj = silu(temb)
        timestep_proj = linear(
            timestep_proj,
            self.weights["condition_embedder.time_proj.weight"],
            self.weights["condition_embedder.time_proj.bias"],
        ).reshape(timestep.shape[0], 6, self.hidden_size)

        encoder_hidden_states = linear(
            encoder_hidden_states,
            self.weights["condition_embedder.text_embedder.linear_1.weight"],
            self.weights["condition_embedder.text_embedder.linear_1.bias"],
        )
        encoder_hidden_states = gelu_tanh(encoder_hidden_states)
        encoder_hidden_states = linear(
            encoder_hidden_states,
            self.weights["condition_embedder.text_embedder.linear_2.weight"],
            self.weights["condition_embedder.text_embedder.linear_2.bias"],
        )
        return temb, timestep_proj, encoder_hidden_states

    def output(self, hidden_states, temb, *, batch: int, frames: int, height: int, width: int):
        pt, ph, pw = self.patch_size
        post_patch_frames = frames // pt
        post_patch_height = height // ph
        post_patch_width = width // pw
        shift, scale = mx.split(self.weights["scale_shift_table"] + temb[:, None, :], 2, axis=1)
        hidden_states = layer_norm(hidden_states, eps=self.eps) * (1.0 + scale) + shift
        hidden_states = hidden_states.astype(weight_dtype(self.weights["proj_out.weight"]))
        hidden_states = linear(
            hidden_states, self.weights["proj_out.weight"], self.weights["proj_out.bias"]
        )
        hidden_states = hidden_states.reshape(
            batch,
            post_patch_frames,
            post_patch_height,
            post_patch_width,
            pt,
            ph,
            pw,
            self.out_channels,
        )
        hidden_states = hidden_states.transpose(0, 7, 1, 4, 2, 5, 3, 6)
        return hidden_states.reshape(batch, self.out_channels, frames, height, width)

    def _forward(self, hidden_states, encoder_hidden_states, timestep, cos, sin):
        batch, _, frames, height, width = hidden_states.shape
        freqs_cis = (cos, sin) if cos is not None else None
        hidden_states = self.patch_embed(hidden_states)
        temb, timestep_proj, encoder_hidden_states = self.condition(timestep, encoder_hidden_states)
        for block in self.blocks:
            hidden_states = block(
                hidden_states, encoder_hidden_states, timestep_proj, freqs_cis=freqs_cis
            )
        return self.output(
            hidden_states, temb, batch=batch, frames=frames, height=height, width=width
        )

    def __call__(self, hidden_states, encoder_hidden_states, timestep, freqs_cis):
        cos, sin = freqs_cis if freqs_cis is not None else (None, None)
        if self._enable_compile and cos is not None:
            signature = (hidden_states.shape, encoder_hidden_states.shape, timestep.shape)
            if self._compiled_forward is not None and signature != self._compiled_signature:
                self._compiled_forward = None
                self._compiled_signature = None
                mx.clear_cache()
            if self._compiled_forward is None:
                self._compiled_forward = mx.compile(self._forward)
                self._compiled_signature = signature
            try:
                return self._compiled_forward(
                    hidden_states, encoder_hidden_states, timestep, cos, sin
                )
            except Exception:  # noqa: BLE001 - fall back to eager if tracing fails.
                self._enable_compile = False
                self._compiled_forward = None
                self._compiled_signature = None
        return self._forward(hidden_states, encoder_hidden_states, timestep, cos, sin)


class FastMetalWan22TransformerBlock:
    """Dense Wan 2.2 block with per-token timestep modulation."""

    def __init__(
        self,
        weights: dict[str, Any],
        *,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        eps: float = 1e-6,
    ):
        self.weights = weights
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps
        self.attn2 = FastMetalCrossAttention(weights, dim=dim, num_heads=num_heads, eps=eps)

    def __call__(self, hidden_states, encoder_hidden_states, timestep_proj, cos, sin):
        orig_dtype = hidden_states.dtype
        batch = hidden_states.shape[0]

        e = self.weights["scale_shift_table"][None] + timestep_proj.astype(mx.float32)
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = [
            part.squeeze(2) for part in mx.split(e, 6, axis=2)
        ]

        norm_hidden = layer_norm(hidden_states.astype(mx.float32), eps=self.eps)
        norm_hidden = (norm_hidden * (1.0 + scale_msa) + shift_msa).astype(orig_dtype)

        query = linear(norm_hidden, self.weights["to_q.weight"], self.weights.get("to_q.bias"))
        key = linear(norm_hidden, self.weights["to_k.weight"], self.weights.get("to_k.bias"))
        value = linear(norm_hidden, self.weights["to_v.weight"], self.weights.get("to_v.bias"))

        query = rms_norm(query, self.weights["norm_q.weight"], eps=self.eps).reshape(
            batch, -1, self.num_heads, self.head_dim
        )
        key = rms_norm(key, self.weights["norm_k.weight"], eps=self.eps).reshape(
            batch, -1, self.num_heads, self.head_dim
        )
        value = value.reshape(batch, -1, self.num_heads, self.head_dim)

        query = apply_rotary_emb(query, cos, sin, is_neox_style=False)
        key = apply_rotary_emb(key, cos, sin, is_neox_style=False)

        attn = mx.fast.scaled_dot_product_attention(
            query.transpose(0, 2, 1, 3),
            key.transpose(0, 2, 1, 3),
            value.transpose(0, 2, 1, 3),
            scale=self.head_dim**-0.5,
        ).transpose(0, 2, 1, 3)
        attn = attn.reshape(batch, -1, self.dim)
        attn = linear(attn, self.weights["to_out.weight"], self.weights.get("to_out.bias"))

        hidden_states = hidden_states + (attn * gate_msa).astype(orig_dtype)
        norm_hidden = layer_norm(
            hidden_states.astype(mx.float32),
            weight=self.weights["self_attn_residual_norm.norm.weight"],
            bias=self.weights["self_attn_residual_norm.norm.bias"],
            eps=self.eps,
        ).astype(orig_dtype)

        cross = self.attn2(norm_hidden, encoder_hidden_states)
        hidden_states = hidden_states + cross
        norm_hidden = layer_norm(hidden_states.astype(mx.float32), eps=self.eps)
        norm_hidden = (norm_hidden * (1.0 + c_scale_msa) + c_shift_msa).astype(orig_dtype)

        ff = linear(
            norm_hidden, self.weights["ffn.fc_in.weight"], self.weights.get("ffn.fc_in.bias")
        )
        ff = gelu_tanh(ff)
        ff = linear(ff, self.weights["ffn.fc_out.weight"], self.weights.get("ffn.fc_out.bias"))
        hidden_states = hidden_states + (ff * c_gate_msa).astype(orig_dtype)
        return hidden_states.astype(orig_dtype)


class FastMetalWan22DiT:
    """Packed Wan 2.2 TI2V DiT with per-token timestep conditioning."""

    def __init__(
        self,
        weights: dict[str, Any],
        blocks: list[FastMetalWan22TransformerBlock],
        config,
        *,
        compile: bool = False,
    ):
        self.weights = weights
        self.blocks = blocks
        self.config = config
        self.num_heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.hidden_size = self.num_heads * self.head_dim
        self.freq_dim = config.freq_dim
        self.patch_size = config.patch_size
        self.out_channels = config.out_channels
        self.eps = config.eps
        self._enable_compile = compile
        self._compiled_forward: Callable[..., Any] | None = None
        self._compiled_signature: tuple | None = None

    def _patch_embed(self, hidden_states):
        batch, channels, frames, height, width = hidden_states.shape
        pt, ph, pw = self.patch_size
        patch_dim = channels * pt * ph * pw
        x = hidden_states.reshape(
            batch, channels, frames // pt, pt, height // ph, ph, width // pw, pw
        )
        x = x.transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(batch, -1, patch_dim)
        return linear(
            x, self.weights["patch_embedding.weight"], self.weights.get("patch_embedding.bias")
        )

    def _condition(self, timestep, encoder_hidden_states):
        batch, seq = timestep.shape
        t_freq = timestep_embedding(timestep.reshape(-1), self.freq_dim).astype(
            weight_dtype(self.weights["condition_embedder.time_embedder.linear_1.weight"])
        )
        temb = linear(
            t_freq,
            self.weights["condition_embedder.time_embedder.linear_1.weight"],
            self.weights["condition_embedder.time_embedder.linear_1.bias"],
        )
        temb = silu(temb)
        temb = linear(
            temb,
            self.weights["condition_embedder.time_embedder.linear_2.weight"],
            self.weights["condition_embedder.time_embedder.linear_2.bias"],
        )
        timestep_proj = linear(
            silu(temb),
            self.weights["condition_embedder.time_proj.weight"],
            self.weights["condition_embedder.time_proj.bias"],
        )
        timestep_proj = timestep_proj.reshape(batch, seq, 6, self.hidden_size)

        ehs = linear(
            encoder_hidden_states,
            self.weights["condition_embedder.text_embedder.linear_1.weight"],
            self.weights["condition_embedder.text_embedder.linear_1.bias"],
        )
        ehs = gelu_tanh(ehs)
        ehs = linear(
            ehs,
            self.weights["condition_embedder.text_embedder.linear_2.weight"],
            self.weights["condition_embedder.text_embedder.linear_2.bias"],
        )
        temb_out = temb.reshape(batch, seq, self.hidden_size)
        return temb_out, timestep_proj, ehs

    def _output(self, hidden_states, temb_out, *, batch, frames, height, width):
        pt, ph, pw = self.patch_size
        post_pt, post_ph, post_pw = frames // pt, height // ph, width // pw
        e = self.weights["scale_shift_table"][None] + temb_out[:, :, None, :].astype(mx.float32)
        shift, scale = [part.squeeze(2) for part in mx.split(e, 2, axis=2)]
        norm = layer_norm(hidden_states.astype(mx.float32), eps=self.eps)
        norm = (norm * (1.0 + scale) + shift).astype(weight_dtype(self.weights["proj_out.weight"]))
        out = linear(norm, self.weights["proj_out.weight"], self.weights["proj_out.bias"])
        out = out.reshape(batch, post_pt, post_ph, post_pw, pt, ph, pw, self.out_channels)
        out = out.transpose(0, 7, 1, 4, 2, 5, 3, 6)
        return out.reshape(batch, self.out_channels, frames, height, width)

    def _forward(self, hidden_states, encoder_hidden_states, timestep, cos, sin):
        batch, _, frames, height, width = hidden_states.shape
        hidden = self._patch_embed(hidden_states)
        temb_out, timestep_proj, ehs = self._condition(timestep, encoder_hidden_states)
        for block in self.blocks:
            hidden = block(hidden, ehs, timestep_proj, cos, sin)
        return self._output(
            hidden, temb_out, batch=batch, frames=frames, height=height, width=width
        )

    def __call__(self, hidden_states, encoder_hidden_states, timestep, freqs_cis):
        cos, sin = freqs_cis
        if self._enable_compile and cos is not None:
            signature = (hidden_states.shape, encoder_hidden_states.shape, timestep.shape)
            if self._compiled_forward is not None and signature != self._compiled_signature:
                self._compiled_forward = None
                self._compiled_signature = None
                mx.clear_cache()
            if self._compiled_forward is None:
                self._compiled_forward = mx.compile(self._forward)
                self._compiled_signature = signature
            try:
                return self._compiled_forward(
                    hidden_states, encoder_hidden_states, timestep, cos, sin
                )
            except Exception:  # noqa: BLE001 - fall back to eager if tracing fails.
                self._enable_compile = False
                self._compiled_forward = None
                self._compiled_signature = None
        return self._forward(hidden_states, encoder_hidden_states, timestep, cos, sin)
