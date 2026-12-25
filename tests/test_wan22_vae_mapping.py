"""Focused synthetic checks for the Wan 2.2 VAE checkpoint mapper."""

from __future__ import annotations

from math import prod

import pytest

from mlx_one.models.video_generation.wan22.vae import (
    Decoder3d,
    Encoder3d,
    Wan22VAE,
)
from mlx_one.models.video_generation.wan22.vae_mapping import (
    _apply_plan_tensor,
    _conversion_plan,
    map_wan22_vae_key,
    map_wan22_vae_shapes,
    map_wan22_vae_weights,
)
from mlx_one.video.checkpoint import CheckpointError


def test_map_wan22_vae_key_nested_paths():
    cases = {
        "decoder.middle.0.residual.0.gamma": "decoder.middle.layers.0.residual.layers.0.weight",
        "decoder.middle.0.residual.2.weight": "decoder.middle.layers.0.residual.layers.2.weight",
        "decoder.middle.0.residual.3.gamma": "decoder.middle.layers.0.residual.layers.3.weight",
        "decoder.middle.0.residual.6.weight": "decoder.middle.layers.0.residual.layers.6.weight",
        "decoder.middle.1.norm.gamma": "decoder.middle.layers.1.norm.weight",
        "decoder.middle.1.to_qkv.weight": "decoder.middle.layers.1.to_qkv.weight",
        "decoder.head.0.gamma": "decoder.head.layers.0.weight",
        "decoder.head.2.weight": "decoder.head.layers.2.weight",
        "encoder.downsamples.0.downsamples.0.residual.0.gamma": (
            "encoder.downsamples.layers.0.downsamples.layers.0.residual.layers.0.weight"
        ),
        "encoder.downsamples.0.downsamples.2.resample.1.weight": (
            "encoder.downsamples.layers.0.downsamples.layers.2.resample.layers.1.weight"
        ),
        "encoder.downsamples.0.downsamples.2.time_conv.weight": (
            "encoder.downsamples.layers.0.downsamples.layers.2.time_conv.weight"
        ),
        "decoder.upsamples.0.upsamples.3.resample.1.weight": (
            "decoder.upsamples.layers.0.upsamples.layers.3.resample.layers.1.weight"
        ),
        "decoder.upsamples.0.upsamples.3.time_conv.weight": (
            "decoder.upsamples.layers.0.upsamples.layers.3.time_conv.weight"
        ),
        "encoder.conv1.weight": "encoder.conv1.weight",
        "conv1.weight": "conv1.weight",
        "mean": "mean",
    }
    for source, expected in cases.items():
        assert map_wan22_vae_key(source) == expected


def test_conversion_plan_layouts_and_rejections():
    assert _conversion_plan((160, 12, 3, 3, 3), (160, 3, 3, 3, 12)) == (
        "transpose",
        (0, 2, 3, 4, 1),
    )
    assert _conversion_plan((160, 160, 3, 3), (160, 3, 3, 160)) == (
        "transpose",
        (0, 2, 3, 1),
    )
    assert _conversion_plan((160, 1, 1, 1), (160,)) == ("reshape", (160,))
    assert _conversion_plan(
        (160, 1, 1, 1), (160,), dest_key="encoder.head.layers.0.weight"
    ) == ("reshape", (160,))
    assert _conversion_plan((160,), (160,)) == ("identity",)

    invalid = [
        ((160, 160, 3, 1), (160, 3, 1, 1, 160)),
        ((160, 1440), (160, 3, 3, 160)),
        ((16, 10), (160,)),
        ((1, 1, 1, 160), (160,)),
    ]
    for source_shape, dest_shape in invalid:
        with pytest.raises(CheckpointError):
            _conversion_plan(source_shape, dest_shape)
    with pytest.raises(CheckpointError):
        _conversion_plan(
            (160, 1, 1, 1), (160,), dest_key="encoder.head.layers.2.bias"
        )


def test_tensor_conversion_layouts():
    import mlx.core as mx

    conv3d = mx.arange(160 * 12 * 3 * 3 * 3, dtype=mx.float32).reshape(160, 12, 3, 3, 3)
    plan = _conversion_plan(tuple(conv3d.shape), (160, 3, 3, 3, 12))
    converted = _apply_plan_tensor(conv3d, plan)
    assert tuple(converted.shape) == (160, 3, 3, 3, 12)

    conv2d = mx.arange(160 * 160 * 3 * 3, dtype=mx.float32).reshape(160, 160, 3, 3)
    plan = _conversion_plan(tuple(conv2d.shape), (160, 3, 3, 160))
    converted = _apply_plan_tensor(conv2d, plan)
    assert tuple(converted.shape) == (160, 3, 3, 160)

    norm = mx.arange(160, dtype=mx.float32).reshape(160, 1, 1, 1)
    plan = _conversion_plan(tuple(norm.shape), (160,))
    converted = _apply_plan_tensor(norm, plan)
    assert tuple(converted.shape) == (160,)


def _tiny_model():
    import mlx.core as mx
    import mlx.nn as nn

    from mlx_one.models.video_generation.wan21.vae_layers import CausalConv3d

    class TinyWan22VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder3d(
                dim=8,
                z_dim=4,
                dim_mult=[1, 1],
                num_res_blocks=1,
                temperal_downsample=[True],
            )
            self.conv1 = CausalConv3d(4, 4, 1)
            self.conv2 = CausalConv3d(4, 4, 1)
            self.decoder = Decoder3d(
                dim=8,
                z_dim=4,
                dim_mult=[1, 1],
                num_res_blocks=1,
                temperal_upsample=[True],
            )
            self.mean = mx.zeros((4,))
            self.std = mx.ones((4,))

    return TinyWan22VAE()


def _source_key(dest_key: str, shape: tuple[int, ...]) -> str:
    parts = [part for part in dest_key.split(".") if part != "layers"]
    source = ".".join(parts)
    if dest_key.endswith(".weight") and len(shape) == 1:
        source = source[: -len(".weight")] + ".gamma"
    return source


def _source_shape(dest_key: str, shape: tuple[int, ...]) -> tuple[int, ...]:
    if len(shape) == 5:
        return (shape[0], shape[4], shape[1], shape[2], shape[3])
    if len(shape) == 4:
        return (shape[0], shape[3], shape[1], shape[2])
    if len(shape) == 1 and dest_key.endswith(".weight"):
        return (shape[0], 1, 1, 1)
    return shape


def _synthetic_inventory(model):
    from mlx.utils import tree_flatten

    inventory = {}
    for name, value in tree_flatten(model.parameters()):
        if name in ("mean", "std"):
            continue
        shape = tuple(value.shape)
        inventory[_source_key(name, shape)] = (_source_shape(name, shape), "BFloat16Storage")
    return inventory


def test_map_wan22_vae_shapes_and_weights_tiny_model():
    import mlx.core as mx
    from mlx.utils import tree_flatten

    model = _tiny_model()
    inventory = _synthetic_inventory(model)
    mapped_shapes = map_wan22_vae_shapes(inventory, model)
    expected_names = {
        name
        for name, _ in tree_flatten(model.parameters())
        if name not in ("mean", "std")
    }
    assert set(mapped_shapes) == expected_names

    tensors = {
        key: mx.zeros(shape, dtype=mx.float32)
        for key, (shape, _) in inventory.items()
    }
    mapped = map_wan22_vae_weights(tensors.items(), model, dtype=mx.float32)
    assert set(mapped) == set(mapped_shapes)
    for name, tensor in mapped.items():
        assert tuple(tensor.shape) == mapped_shapes[name]


def test_map_wan22_vae_rejects_wrong_layout_with_matching_numel():
    import mlx.core as mx
    from mlx.utils import tree_flatten

    model = _tiny_model()
    inventory = _synthetic_inventory(model)
    key = "encoder.downsamples.0.downsamples.1.time_conv.weight"
    dest_key = map_wan22_vae_key(key)
    expected = dict(tree_flatten(model.parameters()))
    dest_shape = tuple(expected[dest_key].shape)
    assert len(dest_shape) == 5
    wrong_shape = (dest_shape[0], dest_shape[4], dest_shape[1], dest_shape[2])
    assert prod(wrong_shape) == prod(dest_shape)

    bad_inventory = dict(inventory)
    bad_inventory[key] = (wrong_shape, "BFloat16Storage")
    with pytest.raises(CheckpointError, match="cannot convert tensor"):
        map_wan22_vae_shapes(bad_inventory, model)

    bad_tensors = {
        name: mx.zeros(shape, dtype=mx.float32)
        for name, (shape, _) in bad_inventory.items()
    }
    with pytest.raises(CheckpointError, match="cannot convert tensor"):
        map_wan22_vae_weights(bad_tensors.items(), model, dtype=mx.float32)


def test_real_wan22_vae_parameter_tree_is_covered():
    model = Wan22VAE()
    inventory = _synthetic_inventory(model)
    mapped = map_wan22_vae_shapes(inventory, model)
    assert len(mapped) == len(inventory)
