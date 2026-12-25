"""Packed INT8 FastMetal DiT checkpoint loading and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mlx_one.video.checkpoint import (
    CheckpointError,
    VideoCheckpoint,
    load_safetensors_dict,
    load_weights_into_module,
    tensor_header,
    validate_inventory,
)

from .config import FastMetalConfig
from .model import (
    FastMetalWan22DiT,
    FastMetalWan22TransformerBlock,
    FastMetalWanDiT,
    FastMetalWanTransformerBlock,
)
from .quant import QuantizedMatrix

FORMAT_VERSION = 1
MANIFEST_FILENAME = "mlx_dit.json"
WEIGHTS_FILENAME = "mlx_dit.safetensors"
GROUP_SIZE = 64
BITS = 8


def _dtype_from_name(name: str):
    import mlx.core as mx

    mapping = {"fp16": mx.float16, "bf16": mx.bfloat16, "fp32": mx.float32}
    if name not in mapping:
        raise CheckpointError(f"denoiser: unsupported dequantized dtype {name}")
    return mapping[name]


def _expected_shapes(config: FastMetalConfig) -> tuple[dict[str, tuple[int, ...]], set[str]]:
    hidden = config.hidden_size
    ffn = config.ffn_dim
    pt, ph, pw = config.patch_size
    patch_dim = config.in_channels * pt * ph * pw
    out_features = config.out_channels * pt * ph * pw
    shapes: dict[str, tuple[int, ...]] = {}
    quantized: set[str] = set()

    def add_quantized(name: str, out_features_: int, in_features: int):
        if in_features % GROUP_SIZE:
            raise CheckpointError(
                f"denoiser: tensor {name} input dimension {in_features} "
                f"is not divisible by {GROUP_SIZE}"
            )
        shapes[name] = (out_features_, in_features // 4)
        shapes[f"{name}.scales"] = (out_features_, in_features // GROUP_SIZE)
        shapes[f"{name}.biases"] = (out_features_, in_features // GROUP_SIZE)
        quantized.add(name)

    def add_plain(name: str, shape: tuple[int, ...]):
        shapes[name] = shape

    add_quantized("patch_embedding.weight", hidden, patch_dim)
    add_plain("patch_embedding.bias", (hidden,))
    add_quantized("condition_embedder.time_embedder.linear_1.weight", hidden, config.freq_dim)
    add_plain("condition_embedder.time_embedder.linear_1.bias", (hidden,))
    add_quantized("condition_embedder.time_embedder.linear_2.weight", hidden, hidden)
    add_plain("condition_embedder.time_embedder.linear_2.bias", (hidden,))
    add_quantized("condition_embedder.time_proj.weight", 6 * hidden, hidden)
    add_plain("condition_embedder.time_proj.bias", (6 * hidden,))
    add_quantized("condition_embedder.text_embedder.linear_1.weight", hidden, config.text_dim)
    add_plain("condition_embedder.text_embedder.linear_1.bias", (hidden,))
    add_quantized("condition_embedder.text_embedder.linear_2.weight", hidden, hidden)
    add_plain("condition_embedder.text_embedder.linear_2.bias", (hidden,))
    add_plain("scale_shift_table", (1, 2, hidden))
    add_quantized("proj_out.weight", out_features, hidden)
    add_plain("proj_out.bias", (out_features,))

    for index in range(config.num_layers):
        prefix = f"blocks.{index}"
        for name in ("to_q", "to_k", "to_v", "to_out"):
            add_quantized(f"{prefix}.{name}.weight", hidden, hidden)
            add_plain(f"{prefix}.{name}.bias", (hidden,))
        add_plain(f"{prefix}.norm_q.weight", (hidden,))
        add_plain(f"{prefix}.norm_k.weight", (hidden,))
        for name in ("to_q", "to_k", "to_v", "to_out"):
            add_quantized(f"{prefix}.attn2.{name}.weight", hidden, hidden)
            add_plain(f"{prefix}.attn2.{name}.bias", (hidden,))
        add_plain(f"{prefix}.attn2.norm_q.weight", (hidden,))
        add_plain(f"{prefix}.attn2.norm_k.weight", (hidden,))
        add_quantized(f"{prefix}.ffn.fc_in.weight", ffn, hidden)
        add_plain(f"{prefix}.ffn.fc_in.bias", (ffn,))
        add_quantized(f"{prefix}.ffn.fc_out.weight", hidden, ffn)
        add_plain(f"{prefix}.ffn.fc_out.bias", (hidden,))
        add_plain(f"{prefix}.scale_shift_table", (1, 6, hidden))
        add_plain(f"{prefix}.self_attn_residual_norm.norm.weight", (hidden,))
        add_plain(f"{prefix}.self_attn_residual_norm.norm.bias", (hidden,))
    return shapes, quantized


def load_fastmetal_dit(checkpoint: VideoCheckpoint, *, compile: bool = False):
    """Load a packed FastMetal INT8 DiT without expanding it to floating point."""
    import mlx.core as mx

    root = checkpoint.root
    manifest_path = root / MANIFEST_FILENAME
    weights_path = root / WEIGHTS_FILENAME
    if not manifest_path.is_file() or not weights_path.is_file():
        raise CheckpointError("denoiser: missing mlx_dit.json or mlx_dit.safetensors")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(
            f"denoiser: unsupported mlx_dit format_version {manifest.get('format_version')}"
        )
    quantization = manifest.get("quantization")
    if (
        not isinstance(quantization, dict)
        or quantization.get("mode") != "affine"
        or quantization.get("bits") != BITS
        or quantization.get("group_size") != GROUP_SIZE
    ):
        raise CheckpointError(
            "denoiser: FastMetal checkpoint must use affine INT8 with group size 64"
        )
    config = FastMetalConfig.from_dict(manifest.get("config", manifest))
    num_blocks = int(manifest.get("num_blocks", config.num_layers))
    if num_blocks != config.num_layers:
        raise CheckpointError(
            f"denoiser: manifest declares {num_blocks} blocks, config declares {config.num_layers}"
        )
    expected_shapes, expected_quantized = _expected_shapes(config)
    header = tensor_header(weights_path)
    validate_inventory("denoiser", header, expected_shapes)
    quantized_keys = manifest.get("quantized_keys", {})
    if not isinstance(quantized_keys, dict):
        raise CheckpointError("denoiser: quantized_keys must be an object")
    missing_quantized = sorted(expected_quantized - quantized_keys.keys())
    if missing_quantized:
        raise CheckpointError(f"denoiser: missing quantized key {missing_quantized[0]}")
    for key in expected_quantized:
        info = quantized_keys[key]
        if not isinstance(info, dict) or not info.get("has_biases"):
            raise CheckpointError(f"denoiser: quantized tensor {key} must include biases")
        _dtype_from_name(info.get("dequantized_dtype", "fp16"))

    arrays = mx.load(str(weights_path))
    weights: dict[str, Any] = {}
    for key in expected_shapes:
        if key.endswith(".scales") or key.endswith(".biases"):
            continue
        if key in expected_quantized:
            info = quantized_keys[key]
            weight = arrays[key]
            scales = arrays[f"{key}.scales"]
            biases = arrays[f"{key}.biases"] if info.get("has_biases") else None
            mx.eval(weight, scales)
            if biases is not None:
                mx.eval(biases)
            weights[key] = QuantizedMatrix(
                weight=weight,
                scales=scales,
                biases=biases,
                mode="affine",
                bits=BITS,
                group_size=GROUP_SIZE,
                dequantized_dtype=_dtype_from_name(info.get("dequantized_dtype", "fp16")),
            )
        else:
            value = arrays[key]
            mx.eval(value)
            weights[key] = value

    block_class = (
        FastMetalWan22TransformerBlock if config.is_wan22 else FastMetalWanTransformerBlock
    )
    blocks = []
    for index in range(num_blocks):
        prefix = f"blocks.{index}."
        block_weights = {
            key[len(prefix):]: value
            for key, value in weights.items()
            if key.startswith(prefix)
        }
        blocks.append(
            block_class(
                block_weights,
                dim=config.hidden_size,
                ffn_dim=config.ffn_dim,
                num_heads=config.num_attention_heads,
                eps=config.eps,
            )
        )
    top_weights = {key: value for key, value in weights.items() if not key.startswith("blocks.")}
    model_class = FastMetalWan22DiT if config.is_wan22 else FastMetalWanDiT
    return model_class(top_weights, blocks, config, compile=compile)


def _text_encoder_paths(root: Path) -> list[Path]:
    index = root / "text_encoder" / "model.safetensors.index.json"
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf-8"))
        names = sorted(set(data["weight_map"].values()))
        return [root / "text_encoder" / name for name in names]
    path = root / "text_encoder" / "model.safetensors"
    if not path.is_file():
        raise CheckpointError("text_encoder: missing text_encoder safetensors")
    return [path]


def expected_umt5_diffusers_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    dim = int(config.get("d_model", 4096))
    d_ff = int(config.get("d_ff", 10240))
    num_layers = int(config.get("num_layers", 24))
    num_heads = int(config.get("num_heads", 64))
    num_buckets = int(config.get("relative_attention_num_buckets", 32))
    vocab = int(config.get("vocab_size", 256384))
    shapes: dict[str, tuple[int, ...]] = {
        "shared.weight": (vocab, dim),
        "encoder.final_layer_norm.weight": (dim,),
    }
    for index in range(num_layers):
        prefix = f"encoder.block.{index}.layer"
        for proj in ("q", "k", "v", "o"):
            shapes[f"{prefix}.0.SelfAttention.{proj}.weight"] = (dim, dim)
        shapes[f"{prefix}.0.SelfAttention.relative_attention_bias.weight"] = (
            num_buckets,
            num_heads,
        )
        shapes[f"{prefix}.0.layer_norm.weight"] = (dim,)
        shapes[f"{prefix}.1.DenseReluDense.wi_0.weight"] = (d_ff, dim)
        shapes[f"{prefix}.1.DenseReluDense.wi_1.weight"] = (d_ff, dim)
        shapes[f"{prefix}.1.DenseReluDense.wo.weight"] = (dim, d_ff)
        shapes[f"{prefix}.1.layer_norm.weight"] = (dim,)
    return shapes


def load_text_encoder(checkpoint: VideoCheckpoint, *, dtype=None):
    """Load the FastMetal Diffusers UMT5 encoder into the native T5 layout."""
    import mlx.core as mx

    from mlx_one.models.video_generation.wan21.t5 import (
        T5Encoder,
        sanitize_umt5_diffusers,
    )

    dtype = mx.bfloat16 if dtype is None else dtype
    root = checkpoint.root
    config_path = root / "text_encoder" / "config.json"
    if not config_path.is_file():
        raise CheckpointError("text_encoder: missing text_encoder/config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    paths = _text_encoder_paths(root)
    inventory = {}
    for path in paths:
        header = tensor_header(path)
        for key, value in header.items():
            if key in inventory:
                raise CheckpointError(f"text_encoder: duplicate tensor {key}")
            inventory[key] = value
    validate_inventory("text_encoder", inventory, expected_umt5_diffusers_shapes(config))
    weights = load_safetensors_dict("text_encoder", paths, dtype=dtype)
    sanitized = sanitize_umt5_diffusers(
        weights, num_layers=int(config.get("num_layers", 24))
    )
    del weights
    model = T5Encoder(
        vocab_size=int(config.get("vocab_size", 256384)),
        dim=int(config.get("d_model", 4096)),
        dim_attn=int(config.get("d_model", 4096)),
        dim_ffn=int(config.get("d_ff", 10240)),
        num_heads=int(config.get("num_heads", 64)),
        num_layers=int(config.get("num_layers", 24)),
        num_buckets=int(config.get("relative_attention_num_buckets", 32)),
        shared_pos=False,
    )
    return load_weights_into_module("text_encoder", model, sanitized, dtype=dtype)
