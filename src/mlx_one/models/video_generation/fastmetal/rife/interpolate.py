"""RIFE 4.25 frame interpolation helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import CancelledError

import numpy as np

from .weights import RIFEBackendError, load_rife_model


def aligned_keyframe_count(
    target_frames: int,
    factor: int,
    temporal_compression: int = 4,
) -> int:
    """Return the smallest VAE-aligned keyframe count that RIFE can expand."""
    if target_frames < 1:
        raise ValueError(f"target_frames must be >= 1, got {target_frames}")
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    if temporal_compression < 1:
        raise ValueError(
            f"temporal_compression must be >= 1, got {temporal_compression}"
        )
    required_intervals = (target_frames - 1 + factor - 1) // factor
    aligned_intervals = (
        (required_intervals + temporal_compression - 1)
        // temporal_compression
        * temporal_compression
    )
    return aligned_intervals + 1


def _require_hwc_rgb(frame: np.ndarray, index: int) -> np.ndarray:
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"frame {index} must have shape HxWx3, got {array.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _to_nhwc(frame: np.ndarray):
    import mlx.core as mx

    return mx.array(frame.astype(np.float32)[None] / 255.0)


def _to_u8(array) -> np.ndarray:
    value = np.clip(np.array(array)[0], 0.0, 1.0)
    return (value * 255.0).round().astype(np.uint8)


def interpolate_pair(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    timestep: float = 0.5,
    *,
    model=None,
    scale: float = 1.0,
    cache_dir=None,
    offline: bool = False,
) -> np.ndarray:
    """Interpolate one RGB frame between two HWC uint8 frames."""
    if not 0.0 < timestep < 1.0:
        raise ValueError(f"timestep must be inside (0, 1), got {timestep}")
    img0 = _require_hwc_rgb(frame_a, 0)
    img1 = _require_hwc_rgb(frame_b, 1)
    if img0.shape != img1.shape:
        raise ValueError(
            f"frame shapes must match, got {img0.shape} and {img1.shape}"
        )
    if model is None:
        model = load_rife_model(cache_dir=cache_dir, offline=offline)
    try:
        import mlx.core as mx

        out = model.inference(_to_nhwc(img0), _to_nhwc(img1), timestep, scale)
        mx.eval(out)
        return _to_u8(out)
    except Exception as exc:
        raise RIFEBackendError(
            f"MLX RIFE interpolation failed at timestep={timestep}: {exc}"
        ) from exc


def interpolate_frames(
    frames: Iterable[np.ndarray],
    factor: int = 2,
    *,
    model=None,
    scale: float = 1.0,
    cache_dir=None,
    offline: bool = False,
    cancel=None,
    progress: Callable[[dict], None] | None = None,
    batch_size: int = 8,
) -> list[np.ndarray]:
    """Expand frames by ``factor``, preserving keyframes and filling intermediates."""
    frame_list = [_require_hwc_rgb(frame, idx) for idx, frame in enumerate(frames)]
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    if len(frame_list) < 2 or factor == 1:
        return [frame.copy() for frame in frame_list]

    first_shape = frame_list[0].shape
    for idx, frame in enumerate(frame_list[1:], start=1):
        if frame.shape != first_shape:
            raise ValueError(
                f"all frames must have the same shape; frame 0={first_shape}, "
                f"frame {idx}={frame.shape}"
            )

    if model is None:
        model = load_rife_model(cache_dir=cache_dir, offline=offline)

    out: list[np.ndarray] = []
    total_pairs = len(frame_list) - 1
    for pair_index, (left, right) in enumerate(
        zip(frame_list[:-1], frame_list[1:], strict=True)
    ):
        if cancel is not None and cancel.is_set():
            raise CancelledError("video generation cancelled")
        out.append(left)
        for step in range(1, factor):
            out.append(
                interpolate_pair(
                    left,
                    right,
                    step / factor,
                    model=model,
                    scale=scale,
                )
            )
        if progress is not None and (
            (pair_index + 1) % batch_size == 0 or pair_index + 1 == total_pairs
        ):
            progress(
                {
                    "stage": "interpolating",
                    "done": pair_index + 1,
                    "total": total_pairs,
                }
            )
    out.append(frame_list[-1])
    return out


def interpolate_to_target(
    frames: Iterable[np.ndarray],
    target_frames: int,
    factor: int = 2,
    *,
    model=None,
    scale: float = 1.0,
    cache_dir=None,
    offline: bool = False,
    cancel=None,
    progress: Callable[[dict], None] | None = None,
    batch_size: int = 8,
) -> list[np.ndarray]:
    """Interpolate frames and trim to the requested target frame count."""
    interpolated = interpolate_frames(
        frames,
        factor=factor,
        model=model,
        scale=scale,
        cache_dir=cache_dir,
        offline=offline,
        cancel=cancel,
        progress=progress,
        batch_size=batch_size,
    )
    if len(interpolated) < target_frames:
        raise RuntimeError(
            f"RIFE produced {len(interpolated)} frames, fewer than requested "
            f"{target_frames}"
        )
    return interpolated[:target_frames]
