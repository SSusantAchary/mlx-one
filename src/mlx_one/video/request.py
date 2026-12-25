"""Backend-free video request validation and result metadata."""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from pathlib import Path

from .profiles import VideoProfile


@dataclass(frozen=True)
class VideoRequest:
    """Validated request for one video clip."""

    prompt: str
    negative_prompt: str
    width: int
    height: int
    frames: int
    fps: int
    steps: int
    seed: int
    guidance: float
    shift: float
    image: str | None = None
    output_path: Path | None = None
    fast: bool = False
    fast_factor: int = 2
    denoised_frames: int | None = None

    @classmethod
    def create(
        cls,
        profile: VideoProfile,
        prompt: str,
        *,
        width: int | None = None,
        height: int | None = None,
        frames: int | None = None,
        fps: int | None = None,
        steps: int | None = None,
        seed: int | None = None,
        negative_prompt: str = "",
        guidance: float | None = None,
        shift: float | None = None,
        image: str | Path | None = None,
        output_path: str | Path | None = None,
        fast: bool = False,
        fast_factor: int = 2,
    ) -> VideoRequest:
        """Apply model-specific limits before any weights are loaded."""
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or len(prompt) > profile.max_prompt_chars
        ):
            raise ValueError(f"prompt must contain 1–{profile.max_prompt_chars} characters")
        if not isinstance(negative_prompt, str) or len(negative_prompt) > profile.max_prompt_chars:
            raise ValueError(
                f"negative_prompt must contain at most {profile.max_prompt_chars} characters"
            )
        width = profile.default_width if width is None else width
        height = profile.default_height if height is None else height
        for size, multiple in (
            (width, profile.width_multiple),
            (height, profile.height_multiple),
        ):
            if (
                type(size) is not int
                or not 64 <= size <= profile.max_side
                or size % multiple
            ):
                raise ValueError(
                    f"width and height must be multiples of {profile.width_multiple}x"
                    f"{profile.height_multiple}, between 64 and {profile.max_side}"
                )
        if width * height > profile.max_pixels:
            raise ValueError(f"video exceeds the {profile.max_pixels}-pixel request limit")
        frames = profile.default_frames if frames is None else frames
        if (
            type(frames) is not int
            or not profile.min_frames <= frames <= profile.max_frames
            or (frames - 1) % profile.frame_multiple
        ):
            raise ValueError(
                f"frames must be {profile.frame_multiple}n+1 between "
                f"{profile.min_frames} and {profile.max_frames}"
            )
        fps = profile.default_fps if fps is None else fps
        if type(fps) is not int or not 1 <= fps <= 60:
            raise ValueError("fps must be an integer from 1 to 60")
        steps = profile.default_steps if steps is None else steps
        if type(steps) is not int or not 1 <= steps <= profile.max_steps:
            raise ValueError(f"steps must be an integer from 1 to {profile.max_steps}")
        if profile.dmd_steps and steps > len(profile.dmd_steps):
            raise ValueError(
                f"{profile.model} supports at most {len(profile.dmd_steps)} DMD steps"
            )
        if seed is None:
            seed = secrets.randbits(32)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        guidance = profile.default_guidance if guidance is None else guidance
        if (
            isinstance(guidance, bool)
            or not isinstance(guidance, (int, float))
            or not math.isfinite(guidance)
            or guidance < 0
        ):
            raise ValueError("guidance must be a finite nonnegative number")
        shift = profile.default_shift if shift is None else shift
        if (
            isinstance(shift, bool)
            or not isinstance(shift, (int, float))
            or not math.isfinite(shift)
            or shift <= 0
        ):
            raise ValueError("shift must be a finite positive number")
        image_path = None
        if image is not None:
            if not profile.supports_i2v:
                raise ValueError(f"{profile.model} does not support image conditioning")
            image_path = Path(image).expanduser()
            if not image_path.is_file():
                raise ValueError(f"input image does not exist: {image_path}")
            image_path = str(image_path.resolve())
        output = None
        if output_path is not None:
            output = Path(output_path).expanduser()
            if output.exists() and output.is_dir():
                raise ValueError(f"output path is a directory: {output}")
            if output.suffix.lower() != ".mp4":
                raise ValueError("output path must use the .mp4 extension")
        if not isinstance(fast, bool):
            raise ValueError("fast must be a boolean")
        denoised_frames = frames
        if fast:
            if not profile.supports_fast:
                raise ValueError(f"{profile.model} does not support fast mode")
            if type(fast_factor) is not int or fast_factor < 2:
                raise ValueError("fast_factor must be an integer >= 2")
            from mlx_one.models.video_generation.fastmetal.rife.interpolate import (
                aligned_keyframe_count,
            )

            denoised_frames = aligned_keyframe_count(
                frames,
                fast_factor,
                temporal_compression=profile.vae_temporal_compression,
            )
            if (
                (denoised_frames - 1) % profile.frame_multiple
                or not profile.min_frames <= denoised_frames <= profile.max_frames
            ):
                raise ValueError(
                    "fast mode requires a VAE-aligned denoised frame count, "
                    f"got {denoised_frames}"
                )
        else:
            fast_factor = 2
        return cls(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            frames=frames,
            fps=fps,
            steps=steps,
            seed=seed,
            guidance=float(guidance),
            shift=float(shift),
            image=image_path,
            output_path=output,
            fast=fast,
            fast_factor=fast_factor,
            denoised_frames=denoised_frames,
        )


@dataclass(frozen=True)
class VideoResult:
    """Exported MP4 path and the actual execution metadata for a generation."""

    output_path: Path
    metadata: dict

    def save(self, path: str | Path) -> None:
        """Copy the exported clip to a caller-selected path."""
        import shutil

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.output_path, target)
