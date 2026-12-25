"""Immutable checkpoint identities and request limits for native video generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files

from mlx_one.engine.contracts import TaskKind


@dataclass(frozen=True)
class VideoProfile:
    """A pinned text-to-video checkpoint and its native execution limits."""

    model: str
    revision: str
    family: str
    default_steps: int
    default_fps: int
    default_width: int
    default_height: int
    default_frames: int
    task: TaskKind = TaskKind.VIDEO_GENERATION
    width_multiple: int = 16
    height_multiple: int = 16
    frame_multiple: int = 4
    min_frames: int = 5
    max_frames: int = 121
    max_side: int = 1280
    max_pixels: int = 1280 * 720
    max_prompt_chars: int = 8192
    max_prompt_tokens: int = 512
    max_steps: int = 50
    default_guidance: float = 5.0
    default_shift: float = 5.0
    default_negative_prompt: str = ""
    supports_i2v: bool = False
    supports_taehv: bool = False
    supports_fast: bool = False
    packed_int8: bool = False
    vae_temporal_compression: int = 4
    vae_spatial_compression: int = 8
    latent_channels: int = 16
    patch_size: tuple[int, int, int] = (1, 2, 2)
    dmd_steps: tuple[int, ...] = ()

    def precision(self) -> dict:
        """Return component-level execution and weight precision."""
        if self.packed_int8:
            return {
                "text_encoder": "bfloat16",
                "denoiser": {
                    "mode": "affine",
                    "bits": 8,
                    "group_size": 64,
                    "axis": "input",
                    "packed_dtype": "uint32",
                    "scales_and_biases": "float16",
                    "scope": "packed DiT linear projections",
                },
                "decoder": "taehv-float32" if self.supports_taehv else "bfloat16",
                "scheduler_latents": "float32",
            }
        if self.family == "wan22-ti2v-5b":
            return {
                "text_encoder": "bfloat16",
                "denoiser": "bfloat16",
                "decoder": "float32",
                "scheduler_latents": "float32",
            }
        return {
            "text_encoder": "bfloat16",
            "denoiser": "bfloat16",
            "decoder": "bfloat16",
            "scheduler_latents": "float32",
        }


VIDEO_PROFILES = (
    VideoProfile(
        "Wan-AI/Wan2.1-T2V-1.3B",
        "37ec512624d61f7aa208f7ea8140a131f93afc9a",
        "wan21-t2v-1.3b",
        default_steps=50,
        default_fps=16,
        default_width=832,
        default_height=480,
        default_frames=81,
        max_frames=121,
        max_side=1280,
        max_pixels=1280 * 720,
        default_guidance=5.0,
        default_shift=5.0,
        vae_spatial_compression=8,
        latent_channels=16,
    ),
    VideoProfile(
        "FastVideo/FastMetal-1.3B-QAD",
        "2dac0154b217adabf8895d6cde7d6d93e68b7bec",
        "fastmetal-1.3b-qad",
        default_steps=3,
        default_fps=16,
        default_width=832,
        default_height=480,
        default_frames=81,
        max_frames=121,
        max_side=1280,
        max_pixels=1280 * 720,
        default_guidance=1.0,
        default_shift=8.0,
        supports_taehv=True,
        supports_fast=True,
        packed_int8=True,
        vae_spatial_compression=8,
        latent_channels=16,
        dmd_steps=(1000, 757, 522),
    ),
    VideoProfile(
        "Wan-AI/Wan2.2-TI2V-5B",
        "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
        "wan22-ti2v-5b",
        default_steps=50,
        default_fps=24,
        default_width=1280,
        default_height=704,
        default_frames=121,
        width_multiple=32,
        height_multiple=32,
        max_frames=121,
        max_side=1280,
        max_pixels=1280 * 704,
        default_guidance=5.0,
        default_shift=5.0,
        supports_i2v=True,
        vae_spatial_compression=16,
        latent_channels=48,
    ),
    VideoProfile(
        "FastVideo/FastMetal-5B-QAD",
        "5e4819ec9c8dd062443cf015bd9022c700eca458",
        "fastmetal-5b-qad",
        default_steps=3,
        default_fps=24,
        default_width=1280,
        default_height=704,
        default_frames=121,
        width_multiple=32,
        height_multiple=32,
        max_frames=121,
        max_side=1280,
        max_pixels=1280 * 704,
        default_guidance=1.0,
        default_shift=5.0,
        supports_taehv=True,
        packed_int8=True,
        vae_spatial_compression=16,
        latent_channels=48,
        dmd_steps=(1000, 757, 522),
    ),
)


def video_profile(model: str) -> VideoProfile:
    """Resolve a supported video checkpoint ID without loading MLX."""
    for profile in VIDEO_PROFILES:
        if model == profile.model:
            return profile
    raise ValueError(f"unknown native video model: {model}")


def artifact_lock(profile: VideoProfile) -> dict:
    """Return the pinned file identities for this checkpoint."""
    path = files("mlx_one.data").joinpath("video_checkpoints.json")
    return json.loads(path.read_text(encoding="utf-8"))[profile.family]
