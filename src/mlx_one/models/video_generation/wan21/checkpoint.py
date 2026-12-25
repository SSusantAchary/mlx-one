"""Strict component loading for the Wan 2.1 T2V 1.3B checkpoint."""

from __future__ import annotations

import json
import re
from pathlib import Path

from mlx_one.video.checkpoint import (
    CheckpointError,
    VideoCheckpoint,
    iter_pth_tensors,
    load_safetensors_dict,
    load_weights_into_module,
    pth_tensor_inventory,
    tensor_header,
    validate_inventory,
)

from .config import Wan21Config
from .model import WanModel, expected_source_shapes
from .t5 import create_umt5_xxl_encoder
from .tokenizer import WanT5Tokenizer
from .vae import WanVAE


def _strip_model_prefix(inventory: dict) -> dict:
    result = {}
    for key, value in inventory.items():
        name = key[6:] if key.startswith("model.") else key
        result[name] = value
    return result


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


def load_dit(checkpoint: VideoCheckpoint, config: Wan21Config, *, dtype=None):
    """Load and validate the Wan 2.1 diffusion transformer."""
    import mlx.core as mx

    dtype = mx.bfloat16 if dtype is None else dtype
    paths = _dit_paths(checkpoint.root)
    inventory = {}
    for path in paths:
        header = tensor_header(path)
        for key, value in header.items():
            name = key[6:] if key.startswith("model.") else key
            if name in inventory:
                raise CheckpointError(f"denoiser: duplicate tensor {name}")
            inventory[name] = value
    validate_inventory("denoiser", inventory, expected_source_shapes(config))
    weights = load_safetensors_dict("denoiser", paths, dtype=dtype)
    sanitized = WanModel.sanitize(weights)
    del weights
    model = WanModel.from_config(config)
    return load_weights_into_module("denoiser", model, sanitized, dtype=dtype)


def expected_t5_source_shapes() -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "token_embedding.weight": (256384, 4096),
        "norm.weight": (4096,),
    }
    for index in range(24):
        prefix = f"blocks.{index}"
        shapes[f"{prefix}.norm1.weight"] = (4096,)
        shapes[f"{prefix}.norm2.weight"] = (4096,)
        for proj in ("q", "k", "v", "o"):
            shapes[f"{prefix}.attn.{proj}.weight"] = (4096, 4096)
        shapes[f"{prefix}.ffn.gate.0.weight"] = (10240, 4096)
        shapes[f"{prefix}.ffn.fc1.weight"] = (10240, 4096)
        shapes[f"{prefix}.ffn.fc2.weight"] = (4096, 10240)
        shapes[f"{prefix}.pos_embedding.embedding.weight"] = (32, 64)
    return shapes


def load_t5(checkpoint: VideoCheckpoint, *, dtype=None):
    """Load and validate the UMT5-XXL text encoder from the pinned .pth file."""
    import mlx.core as mx

    dtype = mx.bfloat16 if dtype is None else dtype
    path = checkpoint.root / "models_t5_umt5-xxl-enc-bf16.pth"
    if not path.is_file():
        raise CheckpointError("text_encoder: missing models_t5_umt5-xxl-enc-bf16.pth")
    inventory = pth_tensor_inventory(path)
    validate_inventory("text_encoder", inventory, expected_t5_source_shapes())
    model = create_umt5_xxl_encoder()

    def mapped():
        for key, tensor in iter_pth_tensors(path, dtype=dtype):
            name = key
            if name.startswith("model."):
                name = name[6:]
            if "ffn.gate.1" in name or "dropout" in name:
                continue
            name = re.sub(r"ffn\.gate\.0\.", "ffn.gate.", name)
            yield name, tensor

    return load_weights_into_module("text_encoder", model, mapped(), dtype=dtype)


def _sanitize_vae_shapes(inventory: dict) -> dict[str, tuple[int, ...]]:
    from .vae import _map_vae_downsample_key, _map_vae_upsample_key

    remapped = {}
    for key, value in inventory.items():
        shape = tuple(value[0]) if isinstance(value, tuple) and len(value) == 2 else tuple(value)
        new_key = key
        if "weight" in new_key:
            if len(shape) == 5:
                shape = (shape[0], shape[2], shape[3], shape[4], shape[1])
            elif len(shape) == 4:
                shape = (shape[0], shape[2], shape[3], shape[1])
        new_key = new_key.replace(".gamma", ".weight")
        new_key = new_key.replace("decoder.middle.0.", "decoder.middle_res1.")
        new_key = new_key.replace("decoder.middle.1.", "decoder.middle_attn.")
        new_key = new_key.replace("decoder.middle.2.", "decoder.middle_res2.")
        new_key = new_key.replace("decoder.head.0.", "decoder.head_norm.")
        new_key = new_key.replace("decoder.head.2.", "decoder.head_conv.")
        new_key = new_key.replace("encoder.middle.0.", "encoder.middle_res1.")
        new_key = new_key.replace("encoder.middle.1.", "encoder.middle_attn.")
        new_key = new_key.replace("encoder.middle.2.", "encoder.middle_res2.")
        new_key = new_key.replace("encoder.head.0.", "encoder.head_norm.")
        new_key = new_key.replace("encoder.head.2.", "encoder.head_conv.")
        if "decoder.upsamples." in new_key:
            new_key = _map_vae_upsample_key(new_key)
        if "encoder.downsamples." in new_key:
            new_key = _map_vae_downsample_key(new_key)
        new_key = re.sub(r"\.residual\.0\.", ".norm1.", new_key)
        new_key = re.sub(r"\.residual\.2\.", ".conv1.", new_key)
        new_key = re.sub(r"\.residual\.3\.", ".norm2.", new_key)
        new_key = re.sub(r"\.residual\.6\.", ".conv2.", new_key)
        new_key = re.sub(r"\.resample\.1\.", ".conv.", new_key)
        if ("to_qkv" in new_key or "proj" in new_key) and "weight" in new_key:
            if len(shape) == 4 and shape[1] == 1 and shape[2] == 1:
                shape = (shape[0], shape[3])
        if "norm" in new_key and "weight" in new_key and len(shape) > 1:
            shape = tuple(axis for axis in shape if axis != 1)
        remapped[new_key] = shape
    return remapped


def load_vae(checkpoint: VideoCheckpoint, *, dtype=None, compile: bool = False):
    """Load and validate the Wan 2.1 3D VAE."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    dtype = mx.bfloat16 if dtype is None else dtype
    path = checkpoint.root / "Wan2.1_VAE.pth"
    if not path.is_file():
        raise CheckpointError("vae: missing Wan2.1_VAE.pth")
    inventory = pth_tensor_inventory(path)
    sanitized_shapes = _sanitize_vae_shapes(inventory)
    model = WanVAE(compile=compile)
    expected = dict(tree_flatten(model.parameters()))
    expected.pop("mean", None)
    expected.pop("std", None)
    validate_inventory("vae", sanitized_shapes, {k: tuple(v.shape) for k, v in expected.items()})
    weights = {}
    for key, tensor in iter_pth_tensors(path, dtype=dtype):
        weights[key] = tensor
    sanitized = WanVAE.sanitize(weights)
    del weights
    return load_weights_into_module(
        "vae", model, sanitized, dtype=dtype, ignore=("mean", "std")
    )


def load_tokenizer(checkpoint: VideoCheckpoint) -> WanT5Tokenizer:
    path = checkpoint.root / "google" / "umt5-xxl" / "tokenizer.json"
    if not path.is_file():
        raise CheckpointError("tokenizer: missing google/umt5-xxl/tokenizer.json")
    return WanT5Tokenizer(path)
