"""Backend-free video checkpoint inventory validation tests."""

from __future__ import annotations

import numpy as np
import pytest

from mlx_one.video.checkpoint import CheckpointError, _TensorRef, validate_inventory


class _FakeStorage:
    def __init__(self, array: np.ndarray, *, key: str = "0", dtype_name: str = "FloatStorage"):
        self.array = array
        self.key = key
        self.dtype_name = dtype_name
        self.numel = array.size

    def materialize(self) -> np.ndarray:
        return self.array


def test_validate_inventory_accepts_pth_shape_dtype_tuple():
    actual = {"token_embedding.weight": ((256384, 4096), "BFloat16Storage")}
    expected = {"token_embedding.weight": (256384, 4096)}
    validate_inventory("text_encoder", actual, expected)


@pytest.mark.parametrize(
    "value",
    [
        ("BFloat16Storage", (256384, 4096)),
        ["BFloat16Storage", [256384, 4096]],
    ],
)
def test_validate_inventory_accepts_safetensors_dtype_shape(value):
    actual = {"token_embedding.weight": value}
    expected = {"token_embedding.weight": (256384, 4096)}
    validate_inventory("text_encoder", actual, expected)


def test_validate_inventory_accepts_bare_shape_tuple():
    actual = {"token_embedding.weight": (256384, 4096)}
    expected = {"token_embedding.weight": (256384, 4096)}
    validate_inventory("text_encoder", actual, expected)


def test_validate_inventory_rejects_wrong_shape_with_component_and_key():
    actual = {"token_embedding.weight": ((256384, 2048), "BFloat16Storage")}
    expected = {"token_embedding.weight": (256384, 4096)}
    with pytest.raises(
        CheckpointError,
        match=r"text_encoder: tensor token_embedding\.weight has shape",
    ):
        validate_inventory("text_encoder", actual, expected)


def test_tensor_ref_materialize_nonzero_offset_float_storage():
    storage = np.arange(20, dtype=np.float32)
    ref = _TensorRef(_FakeStorage(storage), offset=5, size=(3, 2), stride=(2, 1))
    result = ref.materialize()
    expected = np.array([[5, 6], [7, 8], [9, 10]], dtype=np.float32)
    np.testing.assert_array_equal(result, expected)
    assert result.flags.c_contiguous
    assert result.flags.owndata


def test_tensor_ref_materialize_strided_view():
    storage = np.arange(24, dtype=np.float32)
    ref = _TensorRef(_FakeStorage(storage), offset=1, size=(2, 3), stride=(6, 2))
    result = ref.materialize()
    expected = np.array([[1, 3, 5], [7, 9, 11]], dtype=np.float32)
    np.testing.assert_array_equal(result, expected)
    assert result.flags.c_contiguous
    assert result.flags.owndata


def test_tensor_ref_materialize_rejects_out_of_bounds_view():
    storage = np.arange(10, dtype=np.float32)
    ref = _TensorRef(_FakeStorage(storage), offset=8, size=(2, 2), stride=(2, 1))
    with pytest.raises(CheckpointError, match="outside storage"):
        ref.materialize()


def test_tensor_ref_materialize_preserves_bfloat16_bits():
    bits = np.array([0x3F80, 0x4000, 0x4040], dtype=np.uint16)
    ref = _TensorRef(
        _FakeStorage(bits, dtype_name="BFloat16Storage"),
        offset=1,
        size=(2,),
        stride=(1,),
    )
    result = ref.materialize()
    np.testing.assert_array_equal(result, np.array([0x4000, 0x4040], dtype=np.uint16))
    assert result.dtype == np.uint16
    assert result.flags.c_contiguous
    assert result.flags.owndata


def test_validate_inventory_rejects_missing_and_unexpected_keys():
    with pytest.raises(
        CheckpointError,
        match=r"text_encoder: missing tensor token_embedding\.weight",
    ):
        validate_inventory(
            "text_encoder",
            {},
            {"token_embedding.weight": (256384, 4096)},
        )
    with pytest.raises(
        CheckpointError,
        match=r"text_encoder: unexpected tensor extra\.weight",
    ):
        validate_inventory(
            "text_encoder",
            {
                "token_embedding.weight": (256384, 4096),
                "extra.weight": (1,),
            },
            {"token_embedding.weight": (256384, 4096)},
        )
