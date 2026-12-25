"""Wan 2.2 TI2V 5B native MLX pipeline (T2V)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError
from pathlib import Path

from mlx_one.models.video_generation.wan21.sampler import (
    FlowUniPCMultistepScheduler,
)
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

from .checkpoint import (
    load_wan22_dit,
    load_wan22_t5,
    load_wan22_tokenizer,
    load_wan22_vae,
)
from .config import Wan22Config
from .image import PreparedImage, build_i2v_mask, preprocess_image


def _require_active(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise CancelledError("video generation cancelled")


class Wan22Pipeline:
    """Phase-based Wan 2.2 TI2V 5B pipeline (text-to-video)."""

    def __init__(
        self,
        checkpoint: VideoCheckpoint,
        config: Wan22Config,
        *,
        dtype=None,
        compile: bool = False,
    ):
        import mlx.core as mx

        self.checkpoint = checkpoint
        self.config = config
        self.dtype = mx.bfloat16 if dtype is None else dtype
        self.compile = compile

    def _prepare_image(self, request: VideoRequest) -> PreparedImage | None:
        if request.image is None:
            return None
        return preprocess_image(
            request.image,
            max_area=request.width * request.height,
            patch_size=self.config.patch_size,
            vae_stride=self.config.vae_stride,
        )

    def validate_request(self, request: VideoRequest) -> None:
        prepared = self._prepare_image(request)
        if prepared is not None:
            self.config.validate_geometry(
                prepared.width, prepared.height, request.frames
            )
        else:
            self.config.validate_geometry(
                request.width, request.height, request.frames
            )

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

        tokenizer = load_wan22_tokenizer(self.checkpoint)
        t5 = load_wan22_t5(self.checkpoint, dtype=self.dtype)
        try:
            context = self._encode_text(t5, tokenizer, prompt)
            context_null = self._encode_text(t5, tokenizer, negative_prompt or "")
            mx.eval(context, context_null)
            return context, context_null
        finally:
            del t5
            clear_cache()

    def encode_image(self, prepared: PreparedImage):
        import mlx.core as mx

        vae = load_wan22_vae(self.checkpoint, dtype=mx.float32)
        try:
            pixels = mx.array(prepared.pixels, dtype=mx.float32)
            z = vae.encode(pixels)
            mx.eval(z)
            return z.transpose(3, 0, 1, 2)
        finally:
            del vae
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
        image_latent=None,
        i2v_mask=None,
        cancel: threading.Event | None = None,
        progress: Callable[[dict], None] | None = None,
    ):
        import mlx.core as mx

        cancel = cancel or threading.Event()
        model = load_wan22_dit(self.checkpoint, self.config, dtype=self.dtype)
        try:
            context_emb = model.embed_text([context, context_null])
            mx.eval(context_emb)
            context_cfg = mx.concatenate(
                [context_emb[0:1], context_emb[1:2]], axis=0
            )
            _, t_latent, h_latent, w_latent = initial_latents.shape
            f_grid = t_latent // self.config.patch_size[0]
            h_grid = h_latent // self.config.patch_size[1]
            w_grid = w_latent // self.config.patch_size[2]
            rope_cos_sin = model.prepare_rope(
                [(f_grid, h_grid, w_grid), (f_grid, h_grid, w_grid)]
            )
            mx.eval(rope_cos_sin)
            seq_len = self.config.seq_len_from_latent(
                t_latent, h_latent, w_latent
            )
            mask_tokens = None
            if i2v_mask is not None:
                mask_tokens = i2v_mask[0][:, ::2, ::2].reshape(-1)
                if mask_tokens.shape[0] < seq_len:
                    mask_tokens = mx.concatenate(
                        [
                            mask_tokens,
                            mx.ones(
                                (seq_len - mask_tokens.shape[0],),
                                dtype=mask_tokens.dtype,
                            ),
                        ]
                    )
            sampler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.config.num_train_timesteps
            )
            sampler.set_timesteps(steps, shift=shift)
            timestep_list = sampler.timesteps.tolist()
            x_t = initial_latents
            for step_idx, t in enumerate(sampler.timesteps):
                _require_active(cancel)
                timestep_val = timestep_list[step_idx]
                if mask_tokens is not None:
                    t_tokens = mask_tokens * timestep_val
                    if t_tokens.shape[0] < seq_len:
                        t_tokens = mx.concatenate(
                            [
                                t_tokens,
                                mx.full(
                                    (seq_len - t_tokens.shape[0],),
                                    timestep_val,
                                    dtype=mx.float32,
                                ),
                            ]
                        )
                    t_batch = mx.concatenate(
                        [t_tokens[None, :], t_tokens[None, :]], axis=0
                    )
                else:
                    t_batch = mx.array(
                        [timestep_val, timestep_val], dtype=mx.float32
                    )
                preds = model(
                    [x_t, x_t],
                    t=t_batch,
                    context=context_cfg,
                    seq_len=seq_len,
                    rope_cos_sin=rope_cos_sin,
                )
                noise_cond, noise_uncond = preds[0], preds[1]
                noise_pred = noise_uncond + guidance * (noise_cond - noise_uncond)
                x_t = sampler.step(noise_pred, t, x_t)
                if i2v_mask is not None:
                    x_t = (1.0 - i2v_mask) * image_latent + i2v_mask * x_t
                mx.eval(x_t)
                if progress is not None:
                    progress(
                        {
                            "stage": "denoising",
                            "step": step_idx + 1,
                            "total": steps,
                        }
                    )
            return x_t
        finally:
            del model
            clear_cache()

    def decode(self, latents):
        import mlx.core as mx

        vae = load_wan22_vae(self.checkpoint, dtype=mx.float32)
        try:
            z = latents.transpose(1, 2, 3, 0)
            video = vae.decode(z)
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
        prepared = self._prepare_image(request)
        if prepared is not None:
            output_width = prepared.width
            output_height = prepared.height
            source_width = prepared.source_width
            source_height = prepared.source_height
        else:
            output_width = request.width
            output_height = request.height
            source_width = None
            source_height = None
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
            request.prompt, request.negative_prompt
        )
        synchronize()
        timings["text_encode"] = time.perf_counter() - stage
        peak_text = phase_peak_bytes(baseline)

        image_latent = None
        peak_image = None
        if prepared is not None:
            _require_active(cancel)
            emit("encoding_image")
            _require_active(cancel)
            stage = time.perf_counter()
            reset_peak_memory()
            baseline = active_memory_bytes()
            image_latent = self.encode_image(prepared)
            synchronize()
            timings["image_encode"] = time.perf_counter() - stage
            peak_image = phase_peak_bytes(baseline)
            del prepared

        _require_active(cancel)
        emit("denoising")
        _require_active(cancel)
        stage = time.perf_counter()
        reset_peak_memory()
        baseline = active_memory_bytes()
        shape = self.config.latent_shape(
            output_width, output_height, request.frames
        )
        noise = mx.random.normal(
            shape, dtype=mx.float32, key=mx.random.key(request.seed)
        )
        mx.eval(noise)
        i2v_mask = None
        if image_latent is not None:
            i2v_mask = build_i2v_mask(shape)
            initial_latents = (
                (1.0 - i2v_mask) * image_latent + i2v_mask * noise
            )
            mx.eval(initial_latents)
        else:
            initial_latents = noise
        latents = self.denoise(
            initial_latents,
            context,
            context_null,
            steps=request.steps,
            guidance=request.guidance,
            shift=request.shift,
            image_latent=image_latent,
            i2v_mask=i2v_mask,
            cancel=cancel,
            progress=progress,
        )
        synchronize()
        timings["denoise"] = time.perf_counter() - stage
        peak_denoise = phase_peak_bytes(baseline)
        del context, context_null, initial_latents, image_latent, i2v_mask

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
            for value in (
                peak_text,
                peak_image,
                peak_denoise,
                peak_decode,
                peak_export,
            )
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
            "width": output_width,
            "height": output_height,
            "requested_width": request.width,
            "requested_height": request.height,
            "image": request.image,
            "source_width": source_width,
            "source_height": source_height,
            "frames": request.frames,
            "fps": request.fps,
            "steps": request.steps,
            "guidance": request.guidance,
            "shift": request.shift,
            "latent_shape": list(shape),
            "seq_len": self.config.seq_len(
                output_width, output_height, request.frames
            ),
            "precision": self.checkpoint.profile.precision(),
            "image_encode_seconds": timings.get("image_encode"),
            "timings_seconds": timings,
            "memory": {
                "mlx_peak_bytes": job_peak,
                "mlx_peak_text_encode_bytes": peak_text,
                "mlx_peak_image_encode_bytes": peak_image,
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
