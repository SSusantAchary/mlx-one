"""FastMetal 1.3B and 5B native MLX pipelines."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError
from pathlib import Path

from mlx_one.video.checkpoint import VideoCheckpoint
from mlx_one.video.export import export_mp4, frames_to_uint8
from mlx_one.video.request import VideoRequest, VideoResult
from mlx_one.video.runtime import (
    active_memory_bytes,
    cached_memory_bytes,
    clear_cache,
    current_rss_bytes,
    current_rss_source,
    host_rss_peak_bytes,
    phase_peak_bytes,
    reset_peak_memory,
    synchronize,
)

from .checkpoint import load_fastmetal_dit, load_text_encoder
from .config import FastMetalConfig
from .dmd import sample_dmd
from .quant import make_rotary_embeddings
from .taehv import decode_latents_taehv


def _require_active(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise CancelledError("video generation cancelled")


class FastMetalPipeline:
    """Phase-based FastMetal QAD pipeline with packed INT8 DiT and TAEHV decode."""

    def __init__(
        self,
        checkpoint: VideoCheckpoint,
        config: FastMetalConfig,
        *,
        dtype=None,
        compile: bool = False,
        taehv_checkpoint: str | Path | None = None,
        taehv_cache_dir: str | Path | None = None,
        offline: bool = False,
    ):
        import mlx.core as mx

        self.checkpoint = checkpoint
        self.config = config
        self.dtype = mx.float16 if dtype is None else dtype
        self.compile = compile
        self.taehv_checkpoint = taehv_checkpoint
        self.taehv_cache_dir = taehv_cache_dir
        self.offline = offline

    def validate_request(self, request: VideoRequest) -> None:
        profile = self.checkpoint.profile
        self.config.validate_geometry(
            request.width,
            request.height,
            request.frames,
            vae_temporal_compression=profile.vae_temporal_compression,
            vae_spatial_compression=profile.vae_spatial_compression,
        )
        if request.steps > len(profile.dmd_steps):
            raise ValueError(
                f"{profile.model} supports at most {len(profile.dmd_steps)} DMD steps"
            )

    def _encode_text(self, t5, tokenizer, text: str):
        import mlx.core as mx

        tokens = tokenizer(text, max_length=512)
        ids = tokens["input_ids"]
        mask = tokens["attention_mask"]
        embeddings = t5(ids, mask=mask)
        seq_len = int(mask.sum().item())
        context = embeddings[0, :seq_len, :]
        if seq_len < 512:
            padding = mx.zeros((512 - seq_len, context.shape[-1]), dtype=context.dtype)
            context = mx.concatenate([context, padding], axis=0)
        return context.astype(self.dtype)

    def encode_texts(self, prompt: str, negative_prompt: str = "", *, guidance: float = 1.0):
        from mlx_one.models.video_generation.wan21.tokenizer import WanT5Tokenizer

        tokenizer_path = self.checkpoint.root / "tokenizer" / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {tokenizer_path}")
        tokenizer = WanT5Tokenizer(tokenizer_path)
        t5 = load_text_encoder(self.checkpoint, dtype=None)
        try:
            context = self._encode_text(t5, tokenizer, prompt)
            context_null = None
            if guidance > 1.0:
                context_null = self._encode_text(t5, tokenizer, negative_prompt)
            import mlx.core as mx

            if context_null is not None:
                mx.eval(context, context_null)
            else:
                mx.eval(context)
            return context, context_null
        finally:
            del t5
            clear_cache()

    def denoise(
        self,
        initial_latents,
        context,
        context_null,
        *,
        steps: int,
        guidance: float,
        shift: float,
        seed: int,
        cancel: threading.Event | None = None,
        progress: Callable[[dict], None] | None = None,
    ):
        profile = self.checkpoint.profile
        dmd_steps = profile.dmd_steps[:steps]
        model = load_fastmetal_dit(self.checkpoint, compile=self.compile)
        try:
            _, _, frames, height, width = initial_latents.shape
            freqs_cis = make_rotary_embeddings(
                self.config,
                latent_frames=frames,
                latent_height=height,
                latent_width=width,
            )
            return sample_dmd(
                model,
                context,
                initial_latents,
                freqs_cis,
                dmd_denoising_steps=dmd_steps,
                flow_shift=shift,
                warp_denoising_step=self.config.is_wan22,
                seed=seed,
                context_null=context_null,
                guidance=guidance,
                cancel=cancel,
                progress=progress,
            )
        finally:
            del model
            clear_cache()

    def decode(self, latents):
        return decode_latents_taehv(
            latents,
            z_dim=self.config.in_channels,
            checkpoint_path=self.taehv_checkpoint,
            cache_dir=self.taehv_cache_dir,
            offline=self.offline,
        )

    def generate(
        self,
        request: VideoRequest,
        *,
        cancel: threading.Event | None = None,
        progress: Callable[[dict], None] | None = None,
    ) -> VideoResult:
        import mlx.core as mx
        import numpy as np

        if request.output_path is None:
            raise ValueError("output_path is required for video generation")
        self.validate_request(request)
        cancel = cancel or threading.Event()

        def emit(stage: str, **extra) -> None:
            if progress is not None:
                progress({"stage": stage, **extra})

        start = time.perf_counter()
        timings: dict[str, float] = {}
        reset_peak_memory()
        _require_active(cancel)
        emit("loading")
        _require_active(cancel)

        stage = time.perf_counter()
        reset_peak_memory()
        baseline = active_memory_bytes()
        context, context_null = self.encode_texts(
            request.prompt, request.negative_prompt, guidance=request.guidance
        )
        synchronize()
        timings["text_encode"] = time.perf_counter() - stage
        peak_text = phase_peak_bytes(baseline)

        _require_active(cancel)
        emit("denoising")
        _require_active(cancel)
        stage = time.perf_counter()
        reset_peak_memory()
        baseline = active_memory_bytes()
        profile = self.checkpoint.profile
        denoised_frames = request.denoised_frames or request.frames
        shape = self.config.latent_shape(
            request.width,
            request.height,
            denoised_frames,
            vae_temporal_compression=profile.vae_temporal_compression,
            vae_spatial_compression=profile.vae_spatial_compression,
        )
        initial_latents = mx.random.normal(
            shape, dtype=self.dtype, key=mx.random.key(request.seed)
        )
        mx.eval(initial_latents)
        latents = self.denoise(
            initial_latents,
            context,
            context_null,
            steps=request.steps,
            guidance=request.guidance,
            shift=request.shift,
            seed=request.seed,
            cancel=cancel,
            progress=progress,
        )
        synchronize()
        timings["denoise"] = time.perf_counter() - stage
        peak_denoise = phase_peak_bytes(baseline)
        del context, context_null, initial_latents

        _require_active(cancel)
        emit("decoding")
        _require_active(cancel)
        stage = time.perf_counter()
        reset_peak_memory()
        baseline = active_memory_bytes()
        video = self.decode(latents)
        synchronize()
        timings["decode"] = time.perf_counter() - stage
        peak_decode = phase_peak_bytes(baseline)
        del latents

        frames = np.array(video.astype(mx.float32))
        del video
        clear_cache()
        if frames.shape[0] != denoised_frames:
            raise RuntimeError(
                f"TAEHV decoded {frames.shape[0]} frames, expected {denoised_frames}"
            )

        peak_interpolate = None
        interpolated_generated = denoised_frames
        interpolated_added = 0
        interpolator = None
        interpolator_revision = None
        interpolator_model_sha256 = None
        if request.fast:
            _require_active(cancel)
            emit("interpolating")
            _require_active(cancel)
            stage = time.perf_counter()
            reset_peak_memory()
            baseline = active_memory_bytes()
            from mlx_one.models.video_generation.fastmetal.rife import (
                RIFE_MODEL_SHA256,
                RIFE_REVISION,
                interpolate_to_target,
            )

            uint8_frames = frames_to_uint8(frames)
            del frames
            interpolated = interpolate_to_target(
                uint8_frames,
                request.frames,
                factor=request.fast_factor,
                offline=self.offline,
                cancel=cancel,
                progress=progress,
            )
            del uint8_frames
            interpolated_generated = len(interpolated)
            frames = np.stack(interpolated, axis=0)
            del interpolated
            clear_cache()
            timings["interpolate"] = time.perf_counter() - stage
            peak_interpolate = phase_peak_bytes(baseline)
            interpolated_added = request.frames - denoised_frames
            interpolator = "rife-4.25"
            interpolator_revision = RIFE_REVISION
            interpolator_model_sha256 = RIFE_MODEL_SHA256

        _require_active(cancel)
        emit("exporting")
        _require_active(cancel)
        stage = time.perf_counter()
        reset_peak_memory()
        baseline = active_memory_bytes()
        clip = export_mp4(frames, request.output_path, fps=request.fps)
        del frames
        timings["export"] = time.perf_counter() - stage
        peak_export = phase_peak_bytes(baseline)
        timings["total"] = time.perf_counter() - start
        synchronize()
        clear_cache()
        active_after = active_memory_bytes()
        cached_after = cached_memory_bytes()
        host_peak = host_rss_peak_bytes()
        host_current = current_rss_bytes()
        peaks = [
            value
            for value in (
                peak_text,
                peak_denoise,
                peak_decode,
                peak_interpolate,
                peak_export,
            )
            if value is not None
        ]
        job_peak = max(peaks) if peaks else None

        metadata = {
            "model": profile.model,
            "revision": profile.revision,
            "family": profile.family,
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "seed": request.seed,
            "width": request.width,
            "height": request.height,
            "frames": request.frames,
            "fps": request.fps,
            "steps": request.steps,
            "dmd_denoising_steps": list(profile.dmd_steps[: request.steps]),
            "guidance": request.guidance,
            "shift": request.shift,
            "latent_shape": list(shape),
            "decode_backend": "taehv",
            "fast": request.fast,
            "fast_factor": request.fast_factor if request.fast else None,
            "denoised_frames": denoised_frames,
            "interpolated_frames_added": interpolated_added,
            "interpolated_frames_generated": interpolated_generated,
            "exported_frames": clip["frames"],
            "output_fps": request.fps,
            "interpolation_seconds": timings.get("interpolate"),
            "interpolator": interpolator,
            "interpolator_revision": interpolator_revision,
            "interpolator_model_sha256": interpolator_model_sha256,
            "precision": profile.precision(),
            "timings_seconds": timings,
            "memory": {
                "mlx_peak_bytes": job_peak,
                "mlx_peak_text_encode_bytes": peak_text,
                "mlx_peak_denoise_bytes": peak_denoise,
                "mlx_peak_decode_bytes": peak_decode,
                "mlx_peak_interpolate_bytes": peak_interpolate,
                "mlx_peak_export_bytes": peak_export,
                "mlx_active_bytes": active_after,
                "mlx_cached_bytes": cached_after,
                "host_rss_peak_bytes": host_peak,
                "host_rss_peak_source": (
                    "resource.getrusage(RUSAGE_SELF).ru_maxrss "
                    "(process lifetime peak)"
                ),
                "host_rss_current_bytes": host_current,
                "host_rss_current_source": current_rss_source(),
            },
            "clip": clip,
            "output_path": str(request.output_path),
        }
        return VideoResult(Path(request.output_path), metadata)
