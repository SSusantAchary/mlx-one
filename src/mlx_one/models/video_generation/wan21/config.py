"""Configuration and latent geometry for Wan 2.1 T2V 1.3B."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Wan21Config:
    model_type: str = "t2v"
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_len: int = 512
    in_dim: int = 16
    dim: int = 1536
    ffn_dim: int = 8960
    freq_dim: int = 256
    text_dim: int = 4096
    out_dim: int = 16
    num_heads: int = 12
    num_layers: int = 30
    cross_attn_norm: bool = True
    eps: float = 1e-6
    vae_stride: tuple[int, int, int] = (4, 8, 8)
    z_dim: int = 16
    sample_fps: int = 16
    sample_shift: float = 5.0
    sample_steps: int = 50
    sample_guide_scale: float = 5.0
    sample_neg_prompt: str = ""

    @classmethod
    def from_dict(cls, config: dict) -> Wan21Config:
        patch = tuple(int(value) for value in config.get("patch_size", (1, 2, 2)))
        if len(patch) != 3:
            raise ValueError("Wan 2.1 patch_size must have three axes")
        return cls(
            model_type=str(config.get("model_type", "t2v")),
            patch_size=patch,
            text_len=int(config.get("text_len", 512)),
            in_dim=int(config.get("in_dim", 16)),
            dim=int(config.get("dim", 1536)),
            ffn_dim=int(config.get("ffn_dim", 8960)),
            freq_dim=int(config.get("freq_dim", 256)),
            text_dim=int(config.get("text_dim", 4096)),
            out_dim=int(config.get("out_dim", 16)),
            num_heads=int(config.get("num_heads", 12)),
            num_layers=int(config.get("num_layers", 30)),
            cross_attn_norm=bool(config.get("cross_attn_norm", True)),
            eps=float(config.get("eps", 1e-6)),
        )

    @classmethod
    def from_checkpoint(cls, root: str | Path) -> Wan21Config:
        path = Path(root) / "config.json"
        if not path.is_file():
            raise FileNotFoundError(f"Wan 2.1 config.json not found in {root}")
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    def latent_shape(self, width: int, height: int, frames: int) -> tuple[int, int, int, int]:
        temporal, spatial_h, spatial_w = self.vae_stride
        return (
            (frames - 1) // temporal + 1,
            height // spatial_h,
            width // spatial_w,
            self.z_dim,
        )

    def validate_geometry(self, width: int, height: int, frames: int) -> None:
        temporal, spatial_h, spatial_w = self.vae_stride
        if (frames - 1) % temporal:
            raise ValueError(f"frames must satisfy (frames - 1) % {temporal} == 0")
        if height % (spatial_h * self.patch_size[1]) or width % (spatial_w * self.patch_size[2]):
            raise ValueError(
                f"width and height must be multiples of "
                f"{spatial_w * self.patch_size[2]}x{spatial_h * self.patch_size[1]}"
            )
