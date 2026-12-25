"""Native MLX RIFE 4.25 interpolation for FastMetal fast mode."""

from .config import (
    RIFE_CACHE_DIR,
    RIFE_CONFIG_SHA256,
    RIFE_MODEL_SHA256,
    RIFE_REPO_ID,
    RIFE_REVISION,
    RIFE_SOURCE_COMMIT,
    RIFE_SOURCE_PATH,
    RIFE_SOURCE_REPOSITORY,
    RIFE_VERSION,
)
from .interpolate import (
    aligned_keyframe_count,
    interpolate_frames,
    interpolate_pair,
    interpolate_to_target,
)
from .weights import (
    RIFEBackendError,
    RIFEWeightsUnavailableError,
    ensure_rife_weights,
    load_rife_model,
)

__all__ = [
    "RIFEBackendError",
    "RIFE_CACHE_DIR",
    "RIFE_CONFIG_SHA256",
    "RIFE_MODEL_SHA256",
    "RIFE_REPO_ID",
    "RIFE_REVISION",
    "RIFE_SOURCE_COMMIT",
    "RIFE_SOURCE_PATH",
    "RIFE_SOURCE_REPOSITORY",
    "RIFE_VERSION",
    "RIFEWeightsUnavailableError",
    "aligned_keyframe_count",
    "ensure_rife_weights",
    "interpolate_frames",
    "interpolate_pair",
    "interpolate_to_target",
    "load_rife_model",
]
