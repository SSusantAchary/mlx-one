"""Fused residual add + RMSNorm Metal kernel vs the shipped MLX route.

Author: Susant Achary. Opt-in only; the reference path is the default.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("MLXBOOST_NATIVE_TESTS") != "1",
    reason="requires an explicit Metal test session",
)

TOLERANCE = {"float32": 1e-4, "float16": 2e-2, "bfloat16": 5e-2}
BLOCK_TOLERANCE = {"float32": 1e-4, "float16": 5e-2, "bfloat16": 1e-1}


def _reference(x, residual, weight, eps):
    import mlx.core as mx

    return mx.fast.rms_norm(mx.add(x, residual), weight, eps)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(1, 128), (3, 5, 128), (2, 7, 257)])
@pytest.mark.parametrize("threads", [64, 128, 256])
def test_residual_rms_norm_matches_reference(dtype, shape, threads):
    import mlx.core as mx

    from mlx_one.mlxboost.native import experimental_residual_rms_norm

    dt = getattr(mx, dtype)
    mx.random.seed(11)
    x = mx.random.normal(shape).astype(dt)
    residual = mx.random.normal(shape).astype(dt)
    weight = mx.random.normal((shape[-1],)).astype(dt)
    eps = 1e-5

    expected = _reference(x, residual, weight, eps)
    actual = experimental_residual_rms_norm(
        x, residual, weight, eps, enabled=True, threadgroup_size=threads
    )
    mx.eval(actual, expected)

    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    diff = mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32)))
    assert float(diff) <= TOLERANCE[dtype]


def test_disabled_path_is_the_reference_route():
    import mlx.core as mx

    from mlx_one.mlxboost.native import residual_rms_norm

    mx.random.seed(3)
    x = mx.random.normal((4, 128)).astype(mx.float16)
    residual = mx.random.normal((4, 128)).astype(mx.float16)
    weight = mx.random.normal((128,)).astype(mx.float16)

    actual = residual_rms_norm(x, residual, weight, 1e-5, enabled=False)
    expected = _reference(x, residual, weight, 1e-5)
    mx.eval(actual, expected)
    assert bool(mx.all(actual == expected).item())


def test_rejects_mismatched_shapes_and_strided_inputs():
    import mlx.core as mx

    from mlx_one.mlxboost.native import experimental_residual_rms_norm

    x = mx.zeros((4, 128), dtype=mx.float16)
    residual = mx.zeros((4, 64), dtype=mx.float16)
    weight = mx.zeros((128,), dtype=mx.float16)
    with pytest.raises(ValueError):
        experimental_residual_rms_norm(x, residual, weight, 1e-5, enabled=True)

    # MLX computes view strides lazily, so materialize before the layout check.
    strided = mx.zeros((128, 4), dtype=mx.float16).T
    mx.eval(strided)
    with pytest.raises(ValueError):
        experimental_residual_rms_norm(strided, strided, weight, 1e-5, enabled=True)


def test_wrapper_falls_back_for_materialized_strided_input():
    import mlx.core as mx

    from mlx_one.mlxboost.native import residual_rms_norm

    strided = mx.zeros((128, 4), dtype=mx.float16).T
    mx.eval(strided)
    weight = mx.zeros((128,), dtype=mx.float16)
    actual = residual_rms_norm(strided, strided, weight, 1e-5, enabled=True)
    expected = _reference(strided, strided, weight, 1e-5)
    mx.eval(actual, expected)
    assert bool(mx.all(actual == expected).item())


@pytest.mark.parametrize("pair", [False, True])
def test_wrapper_accepts_lazy_transposed_inputs(pair):
    import mlx.core as mx

    from mlx_one.mlxboost.native import (
        residual_rms_norm,
        residual_rms_norm_pair,
    )

    x = mx.arange(512, dtype=mx.float32).reshape(128, 4).T / 512
    residual = mx.arange(512, dtype=mx.float32).reshape(128, 4)[::-1].T / 512
    weight = mx.ones((256,))[::2]
    op = residual_rms_norm_pair if pair else residual_rms_norm
    if pair:
        summed, actual = op(x, residual, weight, enabled=True)
        assert mx.array_equal(summed, x + residual).item()
    else:
        actual = op(x, residual, weight, enabled=True)
    assert mx.allclose(actual, _reference(x, residual, weight, 1e-5), atol=1e-6).item()


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(1, 128), (3, 5, 128), (2, 7, 257)])
@pytest.mark.parametrize("threads", [64, 128, 256])
def test_pair_returns_rounded_sum_and_normalized_output(dtype, shape, threads):
    import mlx.core as mx

    from mlx_one.mlxboost.native import experimental_residual_rms_norm_pair

    dt = getattr(mx, dtype)
    mx.random.seed(17)
    x = mx.random.normal(shape).astype(dt)
    residual = mx.random.normal(shape).astype(dt)
    weight = mx.random.normal((shape[-1],)).astype(dt)
    eps = 1e-5

    expected_sum = mx.add(x, residual)
    expected_normed = mx.fast.rms_norm(expected_sum, weight, eps)
    actual_sum, actual_normed = experimental_residual_rms_norm_pair(
        x, residual, weight, eps, enabled=True, threadgroup_size=threads
    )
    mx.eval(actual_sum, actual_normed, expected_sum, expected_normed)

    assert actual_sum.shape == expected_sum.shape and actual_sum.dtype == expected_sum.dtype
    assert actual_normed.shape == expected_normed.shape
    # The residual sum must be bitwise identical: it is the block's final-add operand.
    assert bool(mx.all(actual_sum == expected_sum).item())
    diff = mx.max(mx.abs(actual_normed.astype(mx.float32) - expected_normed.astype(mx.float32)))
    assert float(diff) <= TOLERANCE[dtype]


def test_pair_reports_dispatch_and_falls_back_on_unsupported_input():
    import mlx.core as mx

    from mlx_one.mlxboost.native import (
        experimental_residual_rms_norm_pair,
        residual_rms_norm_pair,
    )
    from mlx_one.mlxboost.native.capabilities import load_extension

    trace = load_extension().ResidualRmsNormTrace()
    x = mx.random.normal((4, 128)).astype(mx.float16)
    residual = mx.random.normal((4, 128)).astype(mx.float16)
    weight = mx.random.normal((128,)).astype(mx.float16)
    summed, normed = experimental_residual_rms_norm_pair(
        x, residual, weight, 1e-5, enabled=True, trace=trace
    )
    mx.eval(summed, normed)
    assert trace.dispatches == 1

    # A broadcastable residual is unsupported by the kernel but valid for MLX,
    # so the wrapper must take the reference fallback instead of raising.
    broadcast = mx.zeros((1, 128), dtype=mx.float16)
    summed, normed = residual_rms_norm_pair(x, broadcast, weight, 1e-5, enabled=True)
    mx.eval(summed, normed)
    assert summed.shape == x.shape and normed.shape == x.shape

    # A dtype mismatch is unsupported by the kernel but MLX promotes it.
    promoted = mx.zeros((4, 128), dtype=mx.float32)
    summed, normed = residual_rms_norm_pair(x, promoted, weight, 1e-5, enabled=True)
    mx.eval(summed, normed)
    assert summed.dtype == mx.float32


@pytest.fixture
def llama_block():
    from mlx_one.models.language.llama.config import LlamaConfig
    from mlx_one.models.language.llama.reference_math import TransformerBlock

    config = LlamaConfig.from_dict(
        {
            "model_type": "llama",
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-5,
        }
    )
    return TransformerBlock(config)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_llama_post_attention_block_matches_stock(dtype, monkeypatch, llama_block):
    import mlx.core as mx

    import mlx_one.mlxboost.native as native_module
    from mlx_one.mlxboost.native.capabilities import load_extension

    dt = getattr(mx, dtype)
    mx.random.seed(23)
    block = llama_block.eval()
    block.set_dtype(dt)
    x = mx.random.normal((1, 4, block.hidden_size)).astype(dt)

    monkeypatch.delenv("MLX_ONE_METAL_RESIDUAL_RMSNORM", raising=False)
    stock = block(x)

    trace = load_extension().ResidualRmsNormTrace()
    real = native_module.residual_rms_norm_pair

    def spy(*args, **kwargs):
        kwargs["trace"] = trace
        return real(*args, **kwargs)

    monkeypatch.setattr(native_module, "residual_rms_norm_pair", spy)
    monkeypatch.setenv("MLX_ONE_METAL_RESIDUAL_RMSNORM", "1")
    native = block(x)
    mx.eval(stock, native)

    assert trace.dispatches == 1
    assert native.shape == stock.shape and native.dtype == stock.dtype
    diff = mx.max(mx.abs(native.astype(mx.float32) - stock.astype(mx.float32)))
    assert float(diff) <= BLOCK_TOLERANCE[dtype]


def test_llama_training_uses_reference_with_flag_enabled(monkeypatch, llama_block):
    import mlx.core as mx

    import mlx_one.mlxboost.native as native_module

    block = llama_block.train()
    x = mx.random.normal((1, 4, block.hidden_size))
    grad = mx.grad(lambda hidden: mx.sum(block(hidden)))
    flag = "MLX_ONE_METAL_RESIDUAL_RMSNORM"
    monkeypatch.delenv(flag, raising=False)
    expected = grad(x)

    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("Training must use the reference path")

    monkeypatch.setattr(native_module, "residual_rms_norm_pair", unexpected_dispatch)
    monkeypatch.setenv(flag, "1")
    assert mx.array_equal(grad(x), expected).item()


def test_pair_wrapper_uses_reference_during_grad():
    import mlx.core as mx

    from mlx_one.mlxboost.native import residual_rms_norm_pair

    x = mx.random.normal((2, 128))
    residual = mx.random.normal(x.shape)
    weight = mx.ones((128,))

    def loss(hidden, enabled):
        summed, normed = residual_rms_norm_pair(hidden, residual, weight, enabled=enabled)
        return mx.sum(summed + normed)

    grad = mx.grad(loss)
    assert mx.array_equal(grad(x, True), grad(x, False)).item()
