"""G03 default-off, layout/encoding boundaries and independent qualification gates."""

from dataclasses import replace

import pytest

from mlx_one.mlxboost.g03.dispatch import choose_gemv
from mlx_one.mlxboost.g03.schemas import G03Config, GemvRequest
from mlx_one.mlxboost.native.schemas import NativeKernelUnavailable

REQUEST = GemvRequest(
    operation="quantized_gemv_q4",
    bits=4,
    group_size=64,
    shape=(1, 128),
    weight_shape=(33, 16),
    scales_shape=(33, 2),
    biases_shape=(33, 2),
    strides=(128, 1),
    weight_strides=(16, 1),
    scales_strides=(2, 1),
    biases_strides=(2, 1),
    chip="Apple M4",
    gpu_architecture="applegpu_g16g",
    mlx_build_sha256="a" * 64,
)
STATUS = dict(
    loadable=True, mlx_build_sha256="a" * 64, implementation_sha256="b" * 64, binary_sha256="c" * 64
)


def test_disabled_no_backend_probe_and_no_experimental_env():
    def forbidden():
        pytest.fail("disabled G03 initialized backend")

    assert choose_gemv(REQUEST, G03Config(), status_provider=forbidden).reason == "g03_disabled"
    assert not G03Config.from_env({"MLX_ONE_G03": "1", "G03_EXPERIMENTAL": "1"}).experimental
    with pytest.raises(ValueError):
        G03Config.from_env({"MLX_ONE_G03": "yes"})


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"bits": 8}, "unsupported_quantization"),
        ({"bits": 4.0}, "unsupported_quantization"),
        ({"group_size": 16}, "unsupported_quantization"),
        ({"encoding": "mxfp4"}, "unsupported_quantization"),
        ({"encoding": "gguf_q4_k"}, "unsupported_quantization"),
        ({"shape": (2, 128)}, "unsupported_shape"),
        ({"shape": (1, 129)}, "unsupported_shape"),
        ({"weight_shape": (33, 17)}, "unsupported_shape"),
        ({"scales_shape": (33, 3)}, "unsupported_shape"),
        ({"biases_shape": (33, 3)}, "unsupported_shape"),
        ({"strides": (256, 2)}, "unsupported_layout"),
        ({"weight_strides": (1, 33)}, "unsupported_layout"),
        ({"scales_strides": (1, 33)}, "unsupported_layout"),
        ({"biases_strides": (1, 33)}, "unsupported_layout"),
        ({"dtype": "float32"}, "unsupported_dtype"),
        ({"scales_dtype": "bfloat16"}, "unsupported_dtype"),
        ({"weight_dtype": "uint8"}, "unsupported_dtype"),
        ({"stream_device": "cpu"}, "unsupported_stream"),
        ({"mlx_version": "0.33.0"}, "mlx_version_mismatch"),
        ({"chip": "unknown"}, "unsupported_chip"),
        ({"model_architecture": "qwen3"}, "missing_model_identity"),
    ],
)
def test_invalid_scope_falls_back_or_raises(change, reason):
    request = replace(REQUEST, **change)
    config = G03Config(enabled=True, experimental=True)
    decision = choose_gemv(request, config, status_provider=lambda: STATUS)
    assert decision.backend == "mlx_reference" and decision.reason == reason
    with pytest.raises(NativeKernelUnavailable, match=reason):
        choose_gemv(request, replace(config, strict=True), status_provider=lambda: STATUS)


def test_experimental_is_explicit_never_qualified():
    decision = choose_gemv(
        REQUEST, G03Config(enabled=True, experimental=True), status_provider=lambda: STATUS
    )
    assert decision.backend == "mlxboost_native"
    assert decision.reason == "experimental_requested"
    assert "no_qualification" in decision.scope
    assert choose_gemv(REQUEST, G03Config(enabled=True), status_provider=lambda: STATUS).reason == (
        "missing_evidence"
    )


def test_both_bits_and_groups_have_distinct_exact_geometry():
    for bits in (4, 8):
        for group in (32, 64, 128):
            request = replace(
                REQUEST,
                bits=bits,
                operation=f"quantized_gemv_q{bits}",
                group_size=group,
                weight_shape=(33, 128 // (32 // bits)),
                weight_strides=(128 // (32 // bits), 1),
                scales_shape=(33, 128 // group),
                biases_shape=(33, 128 // group),
                scales_strides=(128 // group, 1),
                biases_strides=(128 // group, 1),
            )
            assert request.capability_failure() is None
