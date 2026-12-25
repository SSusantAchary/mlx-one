"""Configuration for packed FastMetal QAD diffusion transformers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FastMetalConfig:
    in_channels: int = 16
    out_channels: int = 16
    num_attention_heads: int = 12
    attention_head_dim: int = 128
    ffn_dim: int = 8960
    num_layers: int = 30
    patch_size: tuple[int, int, int] = (1, 2, 2)
    freq_dim: int = 256
    text_dim: int = 4096
    eps: float = 1e-6
    cross_attn_norm: bool = True
    qk_norm: str = "rms_norm_across_heads"
    rope_max_seq_len: int = 1024

    @classmethod
    def from_dict(cls, config: dict) -> FastMetalConfig:
        patch = tuple(int(value) for value in config.get("patch_size", (1, 2, 2)))
        if len(patch) != 3:
            raise ValueError("FastMetal patch_size must have three axes")
        return cls(
            in_channels=int(config.get("in_channels", 16)),
            out_channels=int(config.get("out_channels", config.get("in_channels", 16))),
            num_attention_heads=int(config.get("num_attention_heads", 12)),
            attention_head_dim=int(config.get("attention_head_dim", 128)),
            ffn_dim=int(config.get("ffn_dim", 8960)),
            num_layers=int(config.get("num_layers", 30)),
            patch_size=patch,
            freq_dim=int(config.get("freq_dim", 256)),
            text_dim=int(config.get("text_dim", 4096)),
            eps=float(config.get("eps", 1e-6)),
            cross_attn_norm=bool(config.get("cross_attn_norm", True)),
            qk_norm=str(config.get("qk_norm", "rms_norm_across_heads")),
            rope_max_seq_len=int(config.get("rope_max_seq_len", 1024)),
        )

    @classmethod
    def from_manifest(cls, root: str | Path) -> FastMetalConfig:
        path = Path(root) / "mlx_dit.json"
        if not path.is_file():
            raise FileNotFoundError(f"mlx_dit.json not found in {root}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(manifest.get("config", manifest))

    @property
    def hidden_size(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def is_wan22(self) -> bool:
        return self.in_channels == 48

    def latent_shape(
        self,
        width: int,
        height: int,
        frames: int,
        *,
        vae_temporal_compression: int = 4,
        vae_spatial_compression: int = 8,
    ) -> tuple[int, int, int, int, int]:
        return (
            1,
            self.in_channels,
            (frames - 1) // vae_temporal_compression + 1,
            height // vae_spatial_compression,
            width // vae_spatial_compression,
        )

    def validate_geometry(
        self,
        width: int,
        height: int,
        frames: int,
        *,
        vae_temporal_compression: int = 4,
        vae_spatial_compression: int = 8,
    ) -> None:
        if (frames - 1) % vae_temporal_compression:
            raise ValueError(f"frames must satisfy (frames - 1) % {vae_temporal_compression} == 0")
        if height % (vae_spatial_compression * self.patch_size[1]) or width % (
            vae_spatial_compression * self.patch_size[2]
        ):
            raise ValueError(
                f"width and height must be multiples of "
                f"{vae_spatial_compression * self.patch_size[2]}x"
                f"{vae_spatial_compression * self.patch_size[1]}"
            )
