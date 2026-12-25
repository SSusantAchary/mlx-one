"""Wan 2.2 checkpoint loading."""

from __future__ import annotations

import json
import math
from pathlib import Path

from mlx_one.video.checkpoint import (
    CheckpointError,
    VideoCheckpoint,
    iter_pth_tensors,
    load_weights_into_module,
    pth_tensor_inventory,
    tensor_header,
    validate_inventory,
)

from .config import Wan22Config
from .model import Wan22Model
from .vae import Wan22VAE
from .vae_mapping import map_wan22_vae_shapes, map_wan22_vae_weights


def load_wan22_vae(checkpoint: VideoCheckpoint, *, dtype=None):
    """Validate and load the Wan 2.2 48-channel VAE from Wan2.2_VAE.pth."""
    import mlx.core as mx

    dtype = mx.bfloat16 if dtype is None else dtype
    path = checkpoint.root / "Wan2.2_VAE.pth"
    if not path.is_file():
        raise CheckpointError("vae: missing Wan2.2_VAE.pth")
    inventory = pth_tensor_inventory(path)
    model = Wan22VAE()
    map_wan22_vae_shapes(inventory, model)
    mapped = map_wan22_vae_weights(
        iter_pth_tensors(path, dtype=dtype), model, dtype=dtype
    )
    return load_weights_into_module(
        "vae", model, mapped, dtype=dtype, ignore=("mean", "std")
    )


def load_wan22_vae_from_pth(path: str | Path, *, dtype=None):
    """Load a Wan 2.2 VAE directly from a local .pth path."""
    import mlx.core as mx

    dtype = mx.bfloat16 if dtype is None else dtype
    source = Path(path).expanduser()
    if not source.is_file():
        raise CheckpointError(f"vae: missing {source}")
    inventory = pth_tensor_inventory(source)
    model = Wan22VAE()
    map_wan22_vae_shapes(inventory, model)
    mapped = map_wan22_vae_weights(
        iter_pth_tensors(source, dtype=dtype), model, dtype=dtype
    )
    return load_weights_into_module(
        "vae", model, mapped, dtype=dtype, ignore=("mean", "std")
    )


def _dit_paths(root: Path) -> list[Path]:
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf-8"))
        names = sorted(set(data["weight_map"].values()))
        return [root / name for name in names]
    path = root / "diffusion_pytorch_model.safetensors"
    if not path.is_file():
        raise CheckpointError("denoiser: missing diffusion_pytorch_model.safetensors")
    return [path]


def _header_shape(value) -> tuple[int, ...]:
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[0], str)
    ):
        return tuple(int(axis) for axis in value[1])
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[1], str)
    ):
        return tuple(int(axis) for axis in value[0])
    return tuple(int(axis) for axis in value)


def _sanitize_dit_key(
    name: str, shape: tuple[int, ...]
) -> tuple[str, tuple[int, ...]]:
    if name == "patch_embedding.weight":
        return "patch_embedding_proj.weight", (shape[0], math.prod(shape[1:]))
    if name == "patch_embedding.bias":
        return "patch_embedding_proj.bias", shape
    if name.startswith("text_embedding.0."):
        return name.replace("text_embedding.0.", "text_embedding_0."), shape
    if name.startswith("text_embedding.2."):
        return name.replace("text_embedding.2.", "text_embedding_1."), shape
    if name.startswith("time_embedding.0."):
        return name.replace("time_embedding.0.", "time_embedding_0."), shape
    if name.startswith("time_embedding.2."):
        return name.replace("time_embedding.2.", "time_embedding_1."), shape
    if name.startswith("time_projection.1."):
        return name.replace("time_projection.1.", "time_projection."), shape
    name = name.replace(".ffn.0.", ".ffn.fc1.")
    name = name.replace(".ffn.2.", ".ffn.fc2.")
    return name, shape


def load_wan22_dit(
    checkpoint: VideoCheckpoint,
    config: Wan22Config,
    *,
    dtype=None,
):
    """Load and validate the Wan 2.2 TI2V 5B diffusion transformer."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    dtype = mx.bfloat16 if dtype is None else dtype
    paths = _dit_paths(checkpoint.root)
    inventory: dict[str, tuple[int, ...]] = {}
    for path in paths:
        header = tensor_header(path)
        for key, value in header.items():
            name = key[6:] if key.startswith("model.") else key
            if name == "freqs":
                continue
            new_name, new_shape = _sanitize_dit_key(name, _header_shape(value))
            if new_name in inventory:
                raise CheckpointError(f"denoiser: duplicate tensor {new_name}")
            inventory[new_name] = new_shape

    model = Wan22Model(config)
    model.set_dtype(dtype)
    model.freqs = model.freqs.astype(mx.float32)
    model._inv_freq = model._inv_freq.astype(mx.float32)
    expected = dict(tree_flatten(model.parameters()))
    expected.pop("freqs", None)
    expected.pop("_inv_freq", None)
    validate_inventory(
        "denoiser",
        inventory,
        {name: tuple(value.shape) for name, value in expected.items()},
    )

    loaded: set[str] = set()
    for path in paths:
        arrays = mx.load(str(path))
        sanitized: dict[str, object] = {}
        for key, tensor in arrays.items():
            name = key[6:] if key.startswith("model.") else key
            if name == "freqs":
                continue
            new_name, new_shape = _sanitize_dit_key(name, tuple(tensor.shape))
            if new_name in sanitized:
                raise CheckpointError(f"denoiser: duplicate tensor {new_name}")
            if tuple(tensor.shape) != new_shape:
                tensor = tensor.reshape(new_shape)
            if dtype is not None and tensor.dtype != dtype:
                tensor = tensor.astype(dtype)
            mx.eval(tensor)
            sanitized[new_name] = tensor
        del arrays
        model.load_weights(list(sanitized.items()), strict=False)
        loaded.update(sanitized.keys())
        del sanitized
        mx.clear_cache()

    missing = sorted(set(expected) - loaded)
    if missing:
        raise CheckpointError(f"denoiser: missing tensor {missing[0]}")
    mx.eval(model.parameters())
    return model


def load_wan22_t5(checkpoint: VideoCheckpoint, *, dtype=None):
    from mlx_one.models.video_generation.wan21.checkpoint import load_t5

    return load_t5(checkpoint, dtype=dtype)


def load_wan22_tokenizer(checkpoint: VideoCheckpoint):
    from mlx_one.models.video_generation.wan21.checkpoint import load_tokenizer

    return load_tokenizer(checkpoint)
