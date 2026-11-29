"""Native MOSS-Image SFT denoiser and Qwen3.5 prompt conditioning."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_one.models.vision_language.qwen3_5.config import Qwen3_5TextConfig
from mlx_one.models.vision_language.qwen3_5.model import Qwen3_5TextModel
from mlx_one.text.chat import ChatTemplate
from mlx_one.text.tokenizers import HFTokenizerAdapter


class MossConditioner(Qwen3_5TextModel):
    """Unpadded final Qwen3.5 text states for positive and empty prompts."""

    def __init__(self, config: dict, tokenizer_root: Path, max_length: int):
        super().__init__(Qwen3_5TextConfig.from_dict(config))
        self._tokenizer = HFTokenizerAdapter.from_directory(tokenizer_root)
        self._template = ChatTemplate.from_directory(tokenizer_root, "qwen3_5", self._tokenizer)
        if self._template.template is None:
            raise ValueError("MOSS requires the pinned Qwen3.5 chat template")
        self._max_length = max_length

    def __call__(self, prompt: str) -> mx.array:
        rendered = self._template.render(
            [{"role": "user", "content": prompt}], enable_thinking=True
        )
        ids = self._tokenizer.encode(
            rendered, add_special_tokens=False, max_length=self._max_length
        )
        hidden, _, _ = super().__call__(mx.array([ids], dtype=mx.int32))
        return hidden


@mx.compile
def _situ(value, gate):
    gate = 4 * mx.tanh(gate / 4) * mx.sigmoid(gate)
    return gate * (25 * mx.tanh(value / 25))


def _rotate(x, angles):
    sin, cos = angles
    first, second = mx.split(x, 2, axis=-1)
    return mx.concatenate(
        [first * cos - second * sin, second * cos + first * sin], axis=-1
    )


class _AttentionBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.q_norm = nn.RMSNorm(dim // heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(dim // heads, eps=1e-6)

    def _attention(self, q, k, v, angles):
        batch, length, dim = v.shape
        shape = (batch, length, self.heads, dim // self.heads)
        q = _rotate(self.q_norm(q.reshape(shape)), angles).transpose(0, 2, 1, 3)
        k = _rotate(self.k_norm(k.reshape(shape)), angles).transpose(0, 2, 1, 3)
        v = v.reshape(shape).transpose(0, 2, 1, 3)
        output = mx.fast.scaled_dot_product_attention(q, k, v, scale=shape[-1] ** -0.5)
        return output.transpose(0, 2, 1, 3).reshape(batch, length, dim)


class _TextBlock(_AttentionBlock):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__(dim, heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_up = nn.Linear(dim, ffn_dim)
        self.ffn_gate = nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def __call__(self, x, angles):
        q, k, v = mx.split(self.qkv(self.norm1(x)), 3, axis=-1)
        x = x + self.proj(self._attention(q, k, v, angles))
        h = self.norm2(x)
        return x + self.ffn_down(_situ(self.ffn_up(h), self.ffn_gate(h)))


class _TextProjection(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, heads):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = [_TextBlock(dim, ffn_dim, heads) for _ in range(2)]

    def __call__(self, x, angles):
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, angles)
        return x


class _JointBlock(_AttentionBlock):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__(dim, heads)
        self.proj = {name: nn.Linear(dim, dim, bias=False) for name in ("q", "k", "v", "o")}
        self.proj.update(
            ffn_up_gate=nn.Linear(dim, 2 * ffn_dim, bias=False),
            ffn_down=nn.Linear(ffn_dim, dim, bias=False),
        )

    def __call__(self, x, angles, modulation):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation
        h = self.norm1(x) * (1 + scale_a) + shift_a
        q, k, v = (self.proj[name](h) for name in ("q", "k", "v"))
        x = x + gate_a * self.proj["o"](self._attention(q, k, v, angles))
        h = self.norm2(x) * (1 + scale_f) + shift_f
        value, gate = mx.split(self.proj["ffn_up_gate"](h), 2, axis=-1)
        return x + gate_f * self.proj["ffn_down"](_situ(value, gate))


class MossDenoiser(nn.Module):
    """MOSS single-stream DiT with four-axis rotary position encoding."""

    def __init__(self, config: dict):
        super().__init__()
        dim, heads = config["dim"], config["num_heads"]
        ffn = config["ffn_dim"]
        channels = config["latent_channels"]
        half = config["freq_dim"] // 2
        self._time_bands = 10000.0 ** (-np.arange(half, dtype=np.float64) / half)
        bands = dim // heads // 8
        self._position_bands = config["rope_base"] ** (-mx.arange(bands, dtype=mx.float32) / bands)
        self.video_embedder = nn.Linear(channels, dim)
        self.text_embedder = _TextProjection(config["text_dim"], dim, ffn, heads)
        self.time_embedding = [nn.Linear(2 * half, dim), nn.SiLU(), nn.Linear(dim, dim)]
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = [_JointBlock(dim, ffn, heads) for _ in range(config["num_layers"])]
        self.final_norm_video = nn.RMSNorm(dim, eps=1e-6)
        self.final_linear_video = nn.Linear(dim, channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def positions(self, rows, cols, length):
        row = mx.repeat(mx.arange(rows, dtype=mx.float32), cols) - (rows - 1) / 2
        col = mx.tile(mx.arange(cols, dtype=mx.float32), rows) - (cols - 1) / 2
        text = mx.arange(length, dtype=mx.float32)
        image_coords = mx.stack([mx.zeros_like(row), mx.full(row.shape, length), row, col], axis=-1)
        zeros = mx.zeros_like(text)
        text_coords = mx.stack([zeros, text, zeros, zeros], axis=-1)
        coords = mx.concatenate([image_coords, text_coords], axis=0)
        phase = (coords[..., None] * self._position_bands).reshape(1, len(coords), 1, -1)
        dtype = self.video_embedder.bias.dtype
        return mx.sin(phase).astype(dtype), mx.cos(phase).astype(dtype)

    def __call__(self, latents, prompt, time, angles, *, skip_layer=None):
        count = latents.shape[1]
        phase = time * self._time_bands
        embedding = np.concatenate([np.cos(phase), np.sin(phase)])[None]
        signal = mx.array(embedding.astype(np.float32)).astype(self.video_embedder.bias.dtype)
        for layer in self.time_embedding:
            signal = layer(signal)
        modulation = mx.split(self.shared_block_modulation(signal)[:, None], 6, axis=-1)
        shift, scale = mx.split(self.video_head_modulation(signal)[:, None], 2, axis=-1)
        video = self.video_embedder(latents.astype(signal.dtype))
        text = self.text_embedder(prompt.astype(signal.dtype), tuple(a[:, count:] for a in angles))
        x = mx.concatenate([video, text], axis=1)
        for index, layer in enumerate(self.layers):
            if index != skip_layer:
                x = layer(x, angles, modulation)
        return self.final_linear_video(self.final_norm_video(x[:, :count]) * (1 + scale) + shift)
