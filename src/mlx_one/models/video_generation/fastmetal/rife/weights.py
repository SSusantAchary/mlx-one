"""Verified RIFE 4.25 weight resolution and model loading."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .config import (
    RIFE_CACHE_DIR,
    RIFE_CONFIG_SHA256,
    RIFE_MODEL_SHA256,
    RIFE_REPO_ID,
    RIFE_REVISION,
)


class RIFEBackendError(RuntimeError):
    """Raised when the MLX RIFE backend cannot be loaded or run."""


class RIFEWeightsUnavailableError(RIFEBackendError):
    """Raised when verified RIFE weights are unavailable."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise RIFEWeightsUnavailableError(f"RIFE {label} not found: {path}")
    actual = _sha256(path)
    if actual != expected:
        raise RIFEWeightsUnavailableError(
            f"RIFE {label} at {path} has sha256 {actual}, expected {expected}"
        )


def ensure_rife_weights(
    *,
    cache_dir: str | Path | None = None,
    offline: bool = False,
) -> Path:
    """Return a verified RIFE 4.25 cache directory, downloading only when allowed."""
    root = Path(cache_dir).expanduser() if cache_dir is not None else RIFE_CACHE_DIR
    config_path = root / "config.json"
    model_path = root / "model.safetensors"
    if config_path.is_file() and model_path.is_file():
        _verify(config_path, RIFE_CONFIG_SHA256, "config.json")
        _verify(model_path, RIFE_MODEL_SHA256, "model.safetensors")
        return root
    if offline:
        missing = [
            name
            for name, path in (
                ("config.json", config_path),
                ("model.safetensors", model_path),
            )
            if not path.is_file()
        ]
        raise RIFEWeightsUnavailableError(
            f"RIFE {RIFE_REVISION} weights are not cached at {root} "
            f"(missing {', '.join(missing)}) and offline mode is enabled"
        )
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import LocalEntryNotFoundError

    root.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=RIFE_REPO_ID,
            revision=RIFE_REVISION,
            allow_patterns=["config.json", "model.safetensors"],
            local_dir=root,
        )
    except (LocalEntryNotFoundError, OSError) as exc:
        raise RIFEWeightsUnavailableError(
            f"RIFE {RIFE_REVISION} weights could not be downloaded: {exc}"
        ) from exc
    _verify(config_path, RIFE_CONFIG_SHA256, "config.json")
    _verify(model_path, RIFE_MODEL_SHA256, "model.safetensors")
    return root


def load_rife_model(
    *,
    cache_dir: str | Path | None = None,
    offline: bool = False,
):
    """Load the verified RIFE 4.25 model."""
    import mlx.core as mx

    from .model import RIFEModel

    root = ensure_rife_weights(cache_dir=cache_dir, offline=offline)
    weights = dict(mx.load(str(root / "model.safetensors")).items())
    model = RIFEModel()
    model.flownet.load_weights(list(weights.items()), strict=True)
    mx.eval(model.flownet.parameters())
    return model
