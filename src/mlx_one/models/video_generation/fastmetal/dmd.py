"""On-device DMD sampling for FastMetal checkpoints."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MLXDMDSchedule:
    """Host-side copy of a flow-match scheduler's (sigmas, timesteps)."""

    sigmas: np.ndarray
    timesteps: np.ndarray

    def sigma_for(self, timestep: float) -> float:
        idx = int(np.argmin(np.abs(self.timesteps - float(timestep))))
        return float(self.sigmas[idx])


def flow_match_schedule(shift: float = 1.0, num_train_timesteps: int = 1000) -> MLXDMDSchedule:
    """Build the full flow-match training schedule used by DMD lookups."""
    timesteps = np.linspace(
        1, num_train_timesteps, num_train_timesteps, dtype=np.float32
    )[::-1].copy()
    sigmas = timesteps / num_train_timesteps
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    timesteps = sigmas * num_train_timesteps
    return MLXDMDSchedule(sigmas=sigmas.astype(np.float32), timesteps=timesteps.astype(np.float32))


def pred_noise_to_pred_video(pred_noise, noise_input_latent, sigma: float):
    return noise_input_latent - sigma * pred_noise


def add_noise(clean_latent, noise, sigma: float):
    return (1.0 - sigma) * clean_latent + sigma * noise


def dmd_step(
    *,
    latents,
    noise_input_latent,
    pred_noise,
    schedule: MLXDMDSchedule,
    timestep: float,
    next_timestep: float | None,
    noise=None,
):
    """Compute one DMD update, optionally re-noising for the next step."""
    del latents
    sigma = schedule.sigma_for(timestep)
    pred_video = pred_noise_to_pred_video(pred_noise, noise_input_latent, sigma)
    if next_timestep is None:
        return pred_video
    if noise is None:
        raise ValueError("dmd_step requires noise when next_timestep is set")
    sigma_next = schedule.sigma_for(next_timestep)
    return add_noise(pred_video, noise, sigma_next)


def build_wan22_dmd_schedule(
    dmd_denoising_steps: Sequence[int] | None = None,
    *,
    flow_shift: float = 5.0,
    warp_denoising_step: bool = True,
) -> tuple[MLXDMDSchedule, list[float]]:
    """Build the Wan 2.2 warped DMD schedule and continuous timesteps."""
    steps = list(dmd_denoising_steps or (1000, 757, 522))
    schedule = flow_match_schedule(shift=flow_shift)
    if warp_denoising_step:
        warped = np.concatenate(
            [schedule.timesteps, np.array([0.0], dtype=np.float32)]
        )
        timesteps = [float(warped[1000 - step]) for step in steps]
    else:
        timesteps = [float(step) for step in steps]
    return schedule, timesteps


def sample_dmd(
    model,
    encoder_hidden_states,
    noise_latents,
    freqs_cis,
    *,
    dmd_denoising_steps: Sequence[int] | None = None,
    flow_shift: float = 8.0,
    warp_denoising_step: bool = False,
    seed: int = 0,
    renoise: Sequence | None = None,
    context_null=None,
    guidance: float = 1.0,
    cancel: threading.Event | None = None,
    progress=None,
):
    """Run the FastMetal DMD loop with fixed or seeded re-noising."""
    import mlx.core as mx

    steps = list(dmd_denoising_steps or (1000, 757, 522))
    if warp_denoising_step:
        schedule, timesteps = build_wan22_dmd_schedule(
            steps, flow_shift=flow_shift, warp_denoising_step=True
        )
    else:
        schedule = flow_match_schedule(shift=flow_shift)
        timesteps = [float(step) for step in steps]

    latents = noise_latents
    batch, _, frames, height, width = latents.shape
    pt, ph, pw = model.patch_size
    tokens = (frames // pt) * (height // ph) * (width // pw)
    per_token = bool(getattr(model.config, "is_wan22", False))
    last = len(timesteps) - 1
    key = mx.random.key(seed)
    numpy_rng = np.random.default_rng(seed)
    for index, timestep in enumerate(timesteps):
        if cancel is not None and cancel.is_set():
            raise CancelledError("video generation cancelled")
        if per_token:
            ts = mx.full((batch, tokens), float(timestep), dtype=mx.float32)
        else:
            ts = mx.array([float(timestep)], dtype=mx.float32)
        pred = model(latents.astype(mx.float16), encoder_hidden_states, ts, freqs_cis)
        if guidance > 1.0 and context_null is not None:
            pred_null = model(latents.astype(mx.float16), context_null, ts, freqs_cis)
            pred = pred_null + guidance * (pred - pred_null)
        noise_input = latents.astype(mx.float32)
        pred_noise = pred.astype(mx.float32)
        if index < last:
            if renoise is not None:
                noise = renoise[index]
            elif per_token:
                noise = mx.array(
                    numpy_rng.standard_normal(tuple(latents.shape)).astype(np.float32)
                )
            else:
                key, subkey = mx.random.split(key)
                noise = mx.random.normal(
                    tuple(latents.shape), dtype=mx.float32, key=subkey
                )
            latents = dmd_step(
                latents=noise_input,
                noise_input_latent=noise_input,
                pred_noise=pred_noise,
                schedule=schedule,
                timestep=float(timestep),
                next_timestep=float(timesteps[index + 1]),
                noise=noise,
            ).astype(latents.dtype)
        else:
            latents = pred_noise_to_pred_video(
                pred_noise, noise_input, schedule.sigma_for(float(timestep))
            ).astype(latents.dtype)
        mx.eval(latents)
        if progress is not None:
            progress({"stage": "denoising", "step": index + 1, "total": len(timesteps)})
    return latents
