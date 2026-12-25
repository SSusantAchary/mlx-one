"""Transformer layers for the Wan 2.1 diffusion transformer."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from .rope import rope_apply


def _residual_gate(x, y, gate):
    return x + y * gate


class WanSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3)
        self.o = nn.Linear(dim, dim)

        self.norm_q = nn.RMSNorm(dim, eps=eps)
        self.norm_k = nn.RMSNorm(dim, eps=eps)

    def _attend(self, x, grid_sizes):
        batch, length, _ = x.shape
        heads, head_dim = self.num_heads, self.head_dim

        qkv = self.qkv(x)
        q, k, v = mx.split(qkv, 3, axis=-1)

        q = self.norm_q(q)
        k = self.norm_k(k)

        q = q.reshape(batch, length, heads, head_dim)
        k = k.reshape(batch, length, heads, head_dim)
        v = v.reshape(batch, length, heads, head_dim)

        q = rope_apply(q, grid_sizes, head_dim)
        k = rope_apply(k, grid_sizes, head_dim)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5)

    def __call__(self, x, grid_sizes):
        batch, length, channels = x.shape
        attn = self._attend(x, grid_sizes)
        return self.o(attn.transpose(0, 2, 1, 3).reshape(batch, length, channels))


class WanCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.o = nn.Linear(dim, dim)

        self.norm_q = nn.RMSNorm(dim, eps=eps)
        self.norm_k = nn.RMSNorm(dim, eps=eps)

    def _attend(self, x, context):
        batch = x.shape[0]
        length_q, length_k = x.shape[1], context.shape[1]
        heads, head_dim = self.num_heads, self.head_dim

        q = self.norm_q(self.q(x))
        kv = self.kv(context)
        k, v = mx.split(kv, 2, axis=-1)
        k = self.norm_k(k)

        q = q.reshape(batch, length_q, heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, length_k, heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, length_k, heads, head_dim).transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5)
        return q, out

    def __call__(self, x, context):
        _, attn = self._attend(x, context)
        batch, _, length, _ = attn.shape
        x = attn.transpose(0, 2, 1, 3).reshape(batch, length, self.dim)
        return self.o(x)


T5_CONTEXT_TOKEN_NUMBER = 512


class WanI2VCrossAttention(WanCrossAttention):
    """Cross-attention with separate image and text paths for I2V."""

    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__(dim, num_heads, eps)
        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        self.norm_k_img = nn.RMSNorm(dim, eps=eps)

    def __call__(self, x, context):
        img_ctx_len = context.shape[1] - T5_CONTEXT_TOKEN_NUMBER
        context_img = context[:, :img_ctx_len]
        context_txt = context[:, img_ctx_len:]

        q, x_txt = self._attend(x, context_txt)

        batch, length = x.shape[:2]
        heads, head_dim = self.num_heads, self.head_dim
        length_img = context_img.shape[1]
        ki = self.norm_k_img(self.k_img(context_img))
        vi = self.v_img(context_img)
        ki = ki.reshape(batch, length_img, heads, head_dim).transpose(0, 2, 1, 3)
        vi = vi.reshape(batch, length_img, heads, head_dim).transpose(0, 2, 1, 3)
        x_img = mx.fast.scaled_dot_product_attention(q, ki, vi, scale=head_dim**-0.5)

        x = (x_txt + x_img).transpose(0, 2, 1, 3).reshape(batch, length, self.dim)
        return self.o(x)


_cross_attn_classes = {
    "t2v": WanCrossAttention,
    "i2v": WanI2VCrossAttention,
}


class WanAttentionBlock(nn.Module):
    """Transformer block with self-attention, cross-attention and FFN."""

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        cross_attn_type: str = "t2v",
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps

        if cross_attn_norm:
            self.norm3 = nn.LayerNorm(dim, eps=eps)
        else:
            self.norm3 = None

        self.self_attn = WanSelfAttention(dim, num_heads, eps)
        self.cross_attn = _cross_attn_classes[cross_attn_type](dim, num_heads, eps)

        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approx="tanh"),
            nn.Linear(ffn_dim, dim),
        )

        self.modulation = mx.zeros((1, 6, dim))

    def __call__(self, x, e, grid_sizes, context):
        e = self.modulation + e

        y = self.self_attn(
            mx.fast.layer_norm(x, e[0, 1], e[0, 0], self.eps),
            grid_sizes,
        )
        x = _residual_gate(x, y, e[:, 2])

        x_normed = self.norm3(x) if self.norm3 is not None else x
        x = x + self.cross_attn(x_normed, context)

        y = self.ffn(mx.fast.layer_norm(x, e[0, 4], e[0, 3], self.eps))
        x = _residual_gate(x, y, e[:, 5])
        return x


class Head(nn.Module):
    """Output head with fused norm+modulate and linear projection."""

    def __init__(
        self,
        dim: int,
        out_dim: int,
        patch_size: tuple[int, int, int],
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        out_features = math.prod(patch_size) * out_dim
        self.linear = nn.Linear(dim, out_features)
        self.modulation = mx.zeros((1, 2, dim))

    def __call__(self, x, e):
        e = self.modulation + e[:, None, :]
        x = mx.fast.layer_norm(x, e[0, 1], e[0, 0], self.eps)
        return self.linear(x)
