"""Wan 2.1 bidirectional diffusion transformer."""

from __future__ import annotations

import math
import re

import mlx.core as mx
import mlx.nn as nn

from .config import Wan21Config
from .layers import Head, WanAttentionBlock


def sinusoidal_embedding_1d(dim: int, position: mx.array) -> mx.array:
    assert dim % 2 == 0
    half = dim // 2
    dtype = position.dtype
    position = position.astype(mx.float32)
    sinusoid = (
        position[:, None]
        * mx.exp(-math.log(10000) * mx.arange(half, dtype=mx.float32) / half)[None, :]
    )
    return mx.concatenate([mx.cos(sinusoid), mx.sin(sinusoid)], axis=1).astype(dtype)


class WanModel(nn.Module):
    def __init__(
        self,
        model_type: str = "t2v",
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_len: int = 512,
        in_dim: int = 16,
        dim: int = 2048,
        ffn_dim: int = 8192,
        freq_dim: int = 256,
        text_dim: int = 4096,
        out_dim: int = 16,
        num_heads: int = 16,
        num_layers: int = 32,
        cross_attn_norm: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.dim = dim
        self.freq_dim = freq_dim

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size, bias=True
        )

        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approx="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

        if model_type == "i2v":
            clip_dim = 1280
            self.img_emb_norm1 = nn.LayerNorm(clip_dim)
            self.img_emb_linear1 = nn.Linear(clip_dim, clip_dim)
            self.img_emb_linear2 = nn.Linear(clip_dim, dim)
            self.img_emb_norm2 = nn.LayerNorm(dim)

        self.blocks = [
            WanAttentionBlock(
                dim,
                ffn_dim,
                num_heads,
                cross_attn_norm,
                eps,
                cross_attn_type=model_type,
            )
            for _ in range(num_layers)
        ]

        self.head = Head(dim, out_dim, patch_size, eps)

    @classmethod
    def from_config(cls, config: Wan21Config) -> WanModel:
        return cls(
            model_type=config.model_type,
            patch_size=config.patch_size,
            text_len=config.text_len,
            in_dim=config.in_dim,
            dim=config.dim,
            ffn_dim=config.ffn_dim,
            freq_dim=config.freq_dim,
            text_dim=config.text_dim,
            out_dim=config.out_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            cross_attn_norm=config.cross_attn_norm,
            eps=config.eps,
        )

    def _embed_image(self, clip_fea: mx.array) -> mx.array:
        x = self.img_emb_norm1(clip_fea)
        x = self.img_emb_linear1(x)
        x = nn.gelu(x)
        x = self.img_emb_linear2(x)
        x = self.img_emb_norm2(x)
        return x

    def compute_time_embedding(self, t: mx.array):
        e = sinusoidal_embedding_1d(self.freq_dim, t)
        t_emb = self.time_embedding(e)
        e0 = self.time_projection(t_emb)
        return t_emb, e0

    def __call__(
        self,
        x: mx.array,
        t: mx.array,
        context: mx.array,
        block_residual: mx.array | None = None,
        precomputed_time: tuple[mx.array, mx.array] | None = None,
        clip_fea: mx.array | None = None,
        first_frame: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        if first_frame is not None:
            x = mx.concatenate([x, first_frame], axis=-1)

        x = self.patch_embedding(x[None])
        _, frames, height, width, _ = x.shape
        grid_sizes = [[frames, height, width]]
        x = x.reshape(1, frames * height * width, self.dim)

        context = self.text_embedding(context[None])

        if clip_fea is not None:
            clip_proj = self._embed_image(clip_fea)
            context = mx.concatenate([clip_proj, context], axis=1)

        if precomputed_time is not None:
            t_emb, e = precomputed_time[0], precomputed_time[1]
        else:
            e = sinusoidal_embedding_1d(self.freq_dim, t)
            t_emb = self.time_embedding(e)
            e = self.time_projection(t_emb)
        e = e.reshape(1, 6, self.dim)

        if block_residual is not None:
            x = x + block_residual
            new_residual = block_residual
        else:
            x_in = x
            for block in self.blocks:
                x = block(x, e, grid_sizes, context)
            new_residual = x - x_in

        x = self.head(x, t_emb)

        pt, ph, pw = self.patch_size
        output = x[0].reshape(frames, height, width, pt, ph, pw, -1)
        output = output.transpose(0, 3, 1, 4, 2, 5, 6)
        output = output.reshape(frames * pt, height * ph, width * pw, -1)
        return output, new_residual

    @staticmethod
    def sanitize(weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Remap PyTorch checkpoint keys to the MLX model format."""
        remapped = {}
        for key, value in weights.items():
            new_key = key
            if "weight_scale" in new_key:
                continue
            if new_key.startswith("model."):
                new_key = new_key[6:]
            if (
                "patch_embedding" in new_key
                and "weight" in new_key
                and len(value.shape) == 5
            ):
                value = mx.transpose(value, (0, 2, 3, 4, 1))
            new_key = new_key.replace("ffn.0.", "ffn.layers.0.")
            new_key = new_key.replace("ffn.2.", "ffn.layers.2.")
            new_key = new_key.replace("text_embedding.0.", "text_embedding.layers.0.")
            new_key = new_key.replace("text_embedding.2.", "text_embedding.layers.2.")
            new_key = new_key.replace("time_embedding.0.", "time_embedding.layers.0.")
            new_key = new_key.replace("time_embedding.2.", "time_embedding.layers.2.")
            new_key = new_key.replace("time_projection.1.", "time_projection.layers.1.")
            new_key = new_key.replace("head.head.", "head.linear.")
            new_key = re.sub(r"img_emb\.proj\.0\.(\w+)", r"img_emb_norm1.\1", new_key)
            new_key = re.sub(r"img_emb\.proj\.1\.(\w+)", r"img_emb_linear1.\1", new_key)
            new_key = re.sub(r"img_emb\.proj\.3\.(\w+)", r"img_emb_linear2.\1", new_key)
            new_key = re.sub(r"img_emb\.proj\.4\.(\w+)", r"img_emb_norm2.\1", new_key)
            remapped[new_key] = value

        remapped = WanModel._merge_qkv_weights(remapped)

        for key in list(remapped.keys()):
            if key.endswith(".modulation"):
                value = remapped[key]
                if value.shape[1] == 6:
                    delta = mx.array([0, 1, 0, 0, 1, 0], dtype=value.dtype)[:, None]
                    remapped[key] = value + delta
                elif value.shape[1] == 2:
                    delta = mx.array([0, 1], dtype=value.dtype)[:, None]
                    remapped[key] = value + delta
        return remapped

    @staticmethod
    def _merge_qkv_weights(weights: dict[str, mx.array]) -> dict[str, mx.array]:
        merged = {}
        consumed = set()
        for key in weights:
            match = re.match(r"(blocks\.\d+\.self_attn)\.(q)\.(weight|bias)$", key)
            if match:
                prefix, _, param = match.groups()
                q_key = f"{prefix}.q.{param}"
                k_key = f"{prefix}.k.{param}"
                v_key = f"{prefix}.v.{param}"
                if q_key in weights and k_key in weights and v_key in weights:
                    merged[f"{prefix}.qkv.{param}"] = mx.concatenate(
                        [weights[q_key], weights[k_key], weights[v_key]], axis=0
                    )
                    consumed.update([q_key, k_key, v_key])
                continue
            match = re.match(r"(blocks\.\d+\.cross_attn)\.(k)\.(weight|bias)$", key)
            if match:
                prefix, _, param = match.groups()
                k_key = f"{prefix}.k.{param}"
                v_key = f"{prefix}.v.{param}"
                if k_key in weights and v_key in weights:
                    merged[f"{prefix}.kv.{param}"] = mx.concatenate(
                        [weights[k_key], weights[v_key]], axis=0
                    )
                    consumed.update([k_key, v_key])
                continue
        for key, value in weights.items():
            if key not in consumed:
                merged[key] = value
        return merged


def expected_source_shapes(config: Wan21Config) -> dict[str, tuple[int, ...]]:
    """Return the required PyTorch checkpoint tensor shapes for a T2V model."""
    dim = config.dim
    ffn = config.ffn_dim
    pt, ph, pw = config.patch_size
    out_features = config.out_dim * pt * ph * pw
    shapes: dict[str, tuple[int, ...]] = {
        "patch_embedding.weight": (dim, config.in_dim, pt, ph, pw),
        "patch_embedding.bias": (dim,),
        "text_embedding.0.weight": (dim, config.text_dim),
        "text_embedding.0.bias": (dim,),
        "text_embedding.2.weight": (dim, dim),
        "text_embedding.2.bias": (dim,),
        "time_embedding.0.weight": (dim, config.freq_dim),
        "time_embedding.0.bias": (dim,),
        "time_embedding.2.weight": (dim, dim),
        "time_embedding.2.bias": (dim,),
        "time_projection.1.weight": (6 * dim, dim),
        "time_projection.1.bias": (6 * dim,),
        "head.head.weight": (out_features, dim),
        "head.head.bias": (out_features,),
        "head.modulation": (1, 2, dim),
    }
    for index in range(config.num_layers):
        prefix = f"blocks.{index}"
        for name in ("self_attn", "cross_attn"):
            for proj in ("q", "k", "v", "o"):
                shapes[f"{prefix}.{name}.{proj}.weight"] = (dim, dim)
                shapes[f"{prefix}.{name}.{proj}.bias"] = (dim,)
            shapes[f"{prefix}.{name}.norm_q.weight"] = (dim,)
            shapes[f"{prefix}.{name}.norm_k.weight"] = (dim,)
        shapes[f"{prefix}.ffn.0.weight"] = (ffn, dim)
        shapes[f"{prefix}.ffn.0.bias"] = (ffn,)
        shapes[f"{prefix}.ffn.2.weight"] = (dim, ffn)
        shapes[f"{prefix}.ffn.2.bias"] = (dim,)
        shapes[f"{prefix}.norm3.weight"] = (dim,)
        shapes[f"{prefix}.norm3.bias"] = (dim,)
        shapes[f"{prefix}.modulation"] = (1, 6, dim)
    return shapes
