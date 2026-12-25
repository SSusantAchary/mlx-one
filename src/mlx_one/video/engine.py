"""Public native video generation API."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from .checkpoint import resolve_checkpoint
from .profiles import VideoProfile, video_profile
from .request import VideoRequest, VideoResult

_SUPPORTED_FAMILIES = frozenset(
    {"wan21-t2v-1.3b", "fastmetal-1.3b-qad", "wan22-ti2v-5b"}
)


class VideoGenerator:
    """Generate one MP4 clip with a pinned native video pipeline."""

    def __init__(self, profile: VideoProfile, checkpoint, pipeline) -> None:
        self.profile = profile
        self.model = profile.model
        self.checkpoint = checkpoint
        self.pipeline = pipeline

    @classmethod
    def from_pretrained(
        cls,
        model: str,
        *,
        checkpoint: str | Path | None = None,
        offline: bool = False,
        dtype=None,
        compile: bool = False,
        verify_digests: bool = False,
    ) -> VideoGenerator:
        """Resolve a pinned profile and checkpoint, then build its native pipeline."""
        profile = video_profile(model)
        if profile.family not in _SUPPORTED_FAMILIES:
            raise ValueError(
                f"native video generation is not wired for {profile.model} "
                f"({profile.family})"
            )
        resolved = resolve_checkpoint(
            profile,
            checkpoint,
            offline=offline,
            verify_digests=verify_digests,
        )
        if profile.family == "wan21-t2v-1.3b":
            from mlx_one.models.video_generation.wan21.config import Wan21Config
            from mlx_one.models.video_generation.wan21.pipeline import Wan21Pipeline

            config = Wan21Config.from_checkpoint(resolved.root)
            pipeline = Wan21Pipeline(resolved, config, dtype=dtype, compile=compile)
        elif profile.family == "wan22-ti2v-5b":
            from mlx_one.models.video_generation.wan22.config import Wan22Config
            from mlx_one.models.video_generation.wan22.pipeline import Wan22Pipeline

            config = Wan22Config.from_checkpoint(resolved.root)
            pipeline = Wan22Pipeline(resolved, config, dtype=dtype, compile=compile)
        elif profile.family == "fastmetal-1.3b-qad":
            from mlx_one.models.video_generation.fastmetal.config import FastMetalConfig
            from mlx_one.models.video_generation.fastmetal.pipeline import FastMetalPipeline

            config = FastMetalConfig.from_manifest(resolved.root)
            pipeline = FastMetalPipeline(
                resolved,
                config,
                dtype=dtype,
                compile=compile,
                offline=offline,
            )
        else:
            raise ValueError(
                f"native video generation is not wired for {profile.model} "
                f"({profile.family})"
            )
        return cls(profile, resolved, pipeline)

    def generate(
        self,
        prompt: str,
        *,
        output: str | Path | None = None,
        output_path: str | Path | None = None,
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
        fast: bool = False,
        fast_factor: int = 2,
        cancel: threading.Event | None = None,
        progress: Callable[[dict], None] | None = None,
    ) -> VideoResult:
        """Validate one request and run the native pipeline."""
        if output is not None and output_path is not None:
            raise ValueError("specify only one of output or output_path")
        target = output if output is not None else output_path
        if target is None:
            raise ValueError("output path is required")
        request = VideoRequest.create(
            self.profile,
            prompt,
            width=width,
            height=height,
            frames=frames,
            fps=fps,
            steps=steps,
            seed=seed,
            negative_prompt=negative_prompt,
            guidance=guidance,
            shift=shift,
            image=image,
            output_path=target,
            fast=fast,
            fast_factor=fast_factor,
        )
        return self.pipeline.generate(request, cancel=cancel, progress=progress)
