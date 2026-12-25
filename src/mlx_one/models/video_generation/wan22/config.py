"""Wan 2.2 TI2V 5B configuration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from mlx_one.video.checkpoint import CheckpointError


@dataclass(frozen=True)
class Wan22Config:
    """Pinned Wan 2.2 TI2V 5B architecture and inference defaults."""

    model_type: str = "ti2v"
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_len: int = 512
    in_dim: int = 48
    dim: int = 3072
    ffn_dim: int = 14336
    freq_dim: int = 256
    text_dim: int = 4096
    out_dim: int = 48
    num_heads: int = 24
    num_layers: int = 30
    window_size: tuple[int, int] = (-1, -1)
    qk_norm: bool = True
    cross_attn_norm: bool = True
    eps: float = 1e-6
    vae_stride: tuple[int, int, int] = (4, 16, 16)
    vae_z_dim: int = 48
    sample_fps: int = 24
    sample_shift: float = 5.0
    sample_steps: int = 50
    sample_guide_scale: float = 5.0
    frame_num: int = 121
    num_train_timesteps: int = 1000

    @classmethod
    def from_checkpoint(cls, root: str | Path) -> Wan22Config:
        path = Path(root) / "config.json"
        if not path.is_file():
            raise CheckpointError("wan22: missing config.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        expected = {
            "model_type": "ti2v",
            "dim": 3072,
            "ffn_dim": 14336,
            "freq_dim": 256,
            "in_dim": 48,
            "out_dim": 48,
            "num_heads": 24,
            "num_layers": 30,
            "text_len": 512,
            "eps": 1e-6,
        }
        for key, value in expected.items():
            actual = data.get(key)
            if actual != value:
                raise CheckpointError(
                    f"wan22: config.json {key}={actual!r}, expected {value!r}"
                )
        return cls()

    def latent_shape(
        self, width: int, height: int, frames: int
    ) -> tuple[int, int, int, int]:
        return (
            self.vae_z_dim,
            (frames - 1) // self.vae_stride[0] + 1,
            height // self.vae_stride[1],
            width // self.vae_stride[2],
        )

    def seq_len_from_latent(self, t: int, h: int, w: int) -> int:
        return math.ceil(
            (h * w) / (self.patch_size[1] * self.patch_size[2]) * t
        )

    def seq_len(self, width: int, height: int, frames: int) -> int:
        _, t, h, w = self.latent_shape(width, height, frames)
        return self.seq_len_from_latent(t, h, w)

    def validate_geometry(self, width: int, height: int, frames: int) -> None:
        if (frames - 1) % self.vae_stride[0] != 0:
            raise ValueError(f"frames must be 4n+1, got {frames}")
        if width % (self.vae_stride[2] * self.patch_size[2]) != 0:
            raise ValueError(f"width must be a multiple of 32, got {width}")
        if height % (self.vae_stride[1] * self.patch_size[1]) != 0:
            raise ValueError(f"height must be a multiple of 32, got {height}")
