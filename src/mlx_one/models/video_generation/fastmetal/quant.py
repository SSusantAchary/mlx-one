"""Packed affine-quantized linear layers and math for FastMetal DiTs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@dataclass(frozen=True)
class QuantizedMatrix:
    weight: mx.array
    scales: mx.array
    biases: mx.array | None
    mode: str = "affine"
    bits: int = 8
    group_size: int = 64
    dequantized_dtype: Any = None


def weight_dtype(weight):
    if isinstance(weight, QuantizedMatrix):
        return weight.dequantized_dtype
    return weight.dtype


def linear(x, weight, bias=None):
    if isinstance(weight, QuantizedMatrix):
        y = mx.quantized_matmul(
            x,
            weight.weight,
            weight.scales,
            weight.biases,
            transpose=True,
            group_size=weight.group_size,
            bits=weight.bits,
            mode=weight.mode,
        ).astype(x.dtype)
    else:
        y = x @ weight.T
    if bias is not None:
        y = y + bias
    return y


def layer_norm(x, weight=None, bias=None, eps: float = 1e-6):
    x_float = x.astype(mx.float32)
    mean = mx.mean(x_float, axis=-1, keepdims=True)
    var = mx.mean(mx.square(x_float - mean), axis=-1, keepdims=True)
    y = (x_float - mean) * mx.rsqrt(var + eps)
    if weight is not None:
        y = y * weight
    if bias is not None:
        y = y + bias
    return y


def rms_norm(x, weight, eps: float = 1e-6):
    orig_dtype = x.dtype
    x_float = x.astype(mx.float32)
    variance = mx.mean(mx.square(x_float), axis=-1, keepdims=True)
    y = x_float * mx.rsqrt(variance + eps)
    return y.astype(orig_dtype) * weight


def gelu_tanh(x):
    return nn.gelu_approx(x)


def silu(x):
    return x * mx.sigmoid(x)


def timestep_embedding(t, dim: int, max_period: int = 10000):
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(0, half, dtype=mx.float32) / half)
    args = t[:, None].astype(mx.float32) * freqs[None]
    embedding = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2:
        embedding = mx.concatenate([embedding, mx.zeros_like(embedding[:, :1])], axis=-1)
    return embedding


def apply_rotary_emb(x, cos, sin, *, is_neox_style: bool = False):
    head_size = x.shape[-1]
    rope_dim = cos.shape[-1]
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    x_float = x.astype(mx.float32)

    if rope_dim == head_size:
        x_pairs = x_float.reshape(*x.shape[:-1], -1, 2)
        x_real = x_pairs[..., 0]
        x_imag = x_pairs[..., 1]
        x_rotated = mx.stack([-x_imag, x_real], axis=-1).reshape(*x.shape)
        return (x_float * cos + x_rotated * sin).astype(x.dtype)

    if is_neox_style:
        x1, x2 = mx.split(x_float, 2, axis=-1)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return mx.concatenate([o1, o2], axis=-1).astype(x.dtype)

    x1 = x_float[..., ::2]
    x2 = x_float[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return mx.stack([o1, o2], axis=-1).reshape(*x.shape).astype(x.dtype)


def scale_residual(residual, x, gate):
    return residual + x * gate


def scale_residual_layer_norm_scale_shift(
    residual,
    x,
    gate,
    shift,
    scale,
    weight=None,
    bias=None,
    eps: float = 1e-6,
):
    if isinstance(gate, int):
        assert gate == 1
        residual_output = residual + x
    else:
        residual_output = residual + x * gate
    normalized = layer_norm(residual_output, weight=weight, bias=bias, eps=eps)
    modulated = normalized * (1.0 + scale) + shift
    return modulated, residual_output


def make_rotary_embeddings(
    config,
    *,
    latent_frames: int,
    latent_height: int,
    latent_width: int,
):
    """Build FastVideo-compatible 3-axis rotary cos/sin tables."""
    head_dim = config.attention_head_dim
    pt, ph, pw = config.patch_size
    post_patch = (
        latent_frames // pt,
        latent_height // ph,
        latent_width // pw,
    )
    rope_dim_list = [
        head_dim - 4 * (head_dim // 6),
        2 * (head_dim // 6),
        2 * (head_dim // 6),
    ]
    axes = [np.arange(size, dtype=np.float32) for size in post_patch]
    grid = np.meshgrid(*axes, indexing="ij")
    cos_parts = []
    sin_parts = []
    for axis, dim in zip(grid, rope_dim_list, strict=True):
        pos = axis.reshape(-1)
        freqs = 1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
        angles = np.outer(pos, freqs)
        cos = np.repeat(np.cos(angles), 2, axis=-1)
        sin = np.repeat(np.sin(angles), 2, axis=-1)
        cos_parts.append(cos)
        sin_parts.append(sin)
    cos = np.concatenate(cos_parts, axis=1).astype(np.float32)
    sin = np.concatenate(sin_parts, axis=1).astype(np.float32)
    return mx.array(cos), mx.array(sin)
