"""Wan 2.1 T2V 1.3B native MLX pipeline."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError
from pathlib import Path

from mlx_one.video.checkpoint import VideoCheckpoint
from mlx_one.video.export import export_mp4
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

from .checkpoint import load_dit, load_t5, load_tokenizer, load_vae
from .config import Wan21Config
from .sampler import FlowUniPCMultistepScheduler


def _require_active(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise CancelledError("video generation cancelled")


class Wan21Pipeline:
    """Phase-based Wan 2.1 T2V pipeline with strict component loading."""

    def __init__(
        self,
        checkpoint: VideoCheckpoint,
        config: Wan21Config,
        *,
        dtype=None,
        compile: bool = False,
    ):
        import mlx.core as mx

        self.checkpoint = checkpoint
        self.config = config
        self.dtype = mx.bfloat16 if dtype is None else dtype
        self.compile = compile

    def validate_request(self, request: VideoRequest) -> None:
        self.config.validate_geometry(request.width, request.height, request.frames)

    def _encode_text(self, t5, tokenizer, text: str):
        import mlx.core as mx

        tokens = tokenizer(text)
        ids = tokens["input_ids"]
        mask = tokens["attention_mask"]
        embeddings = t5(ids, mask=mask)
        seq_len = int(mask.sum().item())
        context = embeddings[0, :seq_len, :]
        if seq_len < self.config.text_len:
            padding = mx.zeros((self.config.text_len - seq_len, context.shape[-1]))
            context = mx.concatenate([context, padding], axis=0)
        return context

    def encode_texts(self, prompt: str, negative_prompt: str = ""):
        import mlx.core as mx

        tokenizer = load_tokenizer(self.checkpoint)
        t5 = load_t5(self.checkpoint, dtype=self.dtype)
        try:
            context = self._encode_text(t5, tokenizer, prompt)
            null_text = negative_prompt if negative_prompt else ""
            context_null = self._encode_text(t5, tokenizer, null_text)
            mx.eval(context, context_null)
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
        cancel: threading.Event | None = None,
        progress: Callable[[dict], None] | None = None,
    ):
        import mlx.core as mx

        cancel = cancel or threading.Event()
        model = load_dit(self.checkpoint, self.config, dtype=self.dtype)
        try:
            sampler = FlowUniPCMultistepScheduler()
            sampler.set_timesteps(steps, shift=shift)
            x_t = initial_latents
            for step_idx, t in enumerate(sampler.timesteps):
                _require_active(cancel)
                t_val = t.reshape(1).astype(mx.float32)
                noise_cond, _ = model(x_t, t=t_val, context=context)
                if guidance > 1.0:
                    noise_uncond, _ = model(x_t, t=t_val, context=context_null)
                    noise_pred = noise_uncond + guidance * (noise_cond - noise_uncond)
                else:
                    noise_pred = noise_cond
                x_t = sampler.step(noise_pred, t, x_t)
                mx.eval(x_t)
                if progress is not None:
                    progress({"stage": "denoising", "step": step_idx + 1, "total": steps})
            return x_t
        finally:
            del model
            clear_cache()

    def decode(self, latents):
        import mlx.core as mx

        vae = load_vae(self.checkpoint, dtype=self.dtype, compile=self.compile)
        try:
            video = vae.decode(latents)
            mx.eval(video)
            return video
        finally:
            del vae
            clear_cache()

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
        context, context_null = self.encode_texts(request.prompt, request.negative_prompt)
        synchronize()
        timings["text_encode"] = time.perf_counter() - stage
        peak_text = phase_peak_bytes(baseline)

        _require_active(cancel)
        emit("denoising")
        _require_active(cancel)
        stage = time.perf_counter()
        reset_peak_memory()
        baseline = active_memory_bytes()
        shape = self.config.latent_shape(request.width, request.height, request.frames)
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

        _require_active(cancel)
        emit("exporting")
        _require_active(cancel)
        stage = time.perf_counter()
        reset_peak_memory()
        baseline = active_memory_bytes()
        frames = np.array(video.astype(mx.float32))
        del video
        clear_cache()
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
            for value in (peak_text, peak_denoise, peak_decode, peak_export)
            if value is not None
        ]
        job_peak = max(peaks) if peaks else None

        metadata = {
            "model": self.checkpoint.profile.model,
            "revision": self.checkpoint.profile.revision,
            "family": self.checkpoint.profile.family,
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "seed": request.seed,
            "width": request.width,
            "height": request.height,
            "frames": request.frames,
            "fps": request.fps,
            "steps": request.steps,
            "guidance": request.guidance,
            "shift": request.shift,
            "latent_shape": list(shape),
            "precision": self.checkpoint.profile.precision(),
            "timings_seconds": timings,
            "memory": {
                "mlx_peak_bytes": job_peak,
                "mlx_peak_text_encode_bytes": peak_text,
                "mlx_peak_denoise_bytes": peak_denoise,
                "mlx_peak_decode_bytes": peak_decode,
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
