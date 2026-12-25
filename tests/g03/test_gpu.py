"""Real affine GEMV parity at the unchanged MLX-One numerical tolerances."""

import os

import pytest


@pytest.fixture(scope="module")
def gpu():
    if os.environ.get("MLXBOOST_G03_GPU_TESTS") != "1":
        pytest.skip("explicit G03 GPU session required")
    from mlx_one.mlxboost.native.capabilities import load_extension

    module = load_extension()
    if not hasattr(module, "quantized_gemv"):
        pytest.skip("native wheel does not contain G03 kernels")
    import mlx.core as mx

    return mx, module


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("width,outputs", [(128, 1), (128, 3), (256, 33), (896, 128), (4096, 129)])
def test_packed_affine_parity_streams_and_unchanged_inputs(gpu, bits, dtype, group, width, outputs):
    mx, module = gpu
    from mlx_one.mlxboost.g03.schemas import TOLERANCES

    mx.random.seed(7)
    x = mx.random.normal((1, 1, width)).astype(getattr(mx, dtype))
    w, s, b = mx.quantize(
        mx.random.normal((outputs, width)).astype(getattr(mx, dtype)), bits=bits, group_size=group
    )
    mx.eval(x, w, s, b)
    checksum = int(mx.sum(w.astype(mx.uint64)).item())
    reference = mx.quantized_matmul(
        x, w, scales=s, biases=b, transpose=True, bits=bits, group_size=group
    )
    for threads in (64, 128, 256):
        stream = mx.new_stream(mx.gpu)
        actual = module.quantized_gemv(
            x, w, s, b, bits=bits, group_size=group, threadgroup_size=threads, stream=stream
        )
        mx.eval(actual, reference)
        atol, rtol = TOLERANCES[dtype]
        assert bool(mx.allclose(actual, reference, atol=atol, rtol=rtol).item())
        assert actual.shape == (1, 1, outputs) and actual.dtype == x.dtype
    assert checksum == int(mx.sum(w.astype(mx.uint64)).item())


def test_invalid_input_transforms_and_unqualified_fallback(gpu):
    mx, module = gpu
    from mlx_one.mlxboost.g03 import G03Config, gemv
    from mlx_one.mlxboost.native.schemas import NativeKernelUnavailable

    x = mx.ones((1, 128), dtype=mx.float16)
    w, s, b = mx.quantize(mx.ones((32, 128), dtype=mx.float16), bits=4, group_size=64)
    expected = mx.quantized_matmul(x, w, scales=s, biases=b, transpose=True, bits=4, group_size=64)
    for config, reason in (
        (G03Config(), "g03_disabled"),
        (G03Config(enabled=True), "missing_evidence"),
    ):
        out, decision = gemv(x, w, s, b, bits=4, group_size=64, config=config, return_decision=True)
        mx.eval(out, expected)
        assert decision.reason == reason
        assert bool(mx.all(out == expected).item())
    with pytest.raises(NativeKernelUnavailable, match="missing_evidence"):
        gemv(x, w, s, b, bits=4, group_size=64, config=G03Config(enabled=True, strict=True))
    for kwargs in (dict(bits=3, group_size=64), dict(bits=4, group_size=16)):
        with pytest.raises(ValueError, match="unsupported_quantization"):
            module.quantized_gemv(x, w, s, b, **kwargs)
    with pytest.raises(ValueError, match="unsupported_shape"):
        module.quantized_gemv(mx.ones((2, 128), dtype=mx.float16), w, s, b, bits=4, group_size=64)
    strided = mx.ones((128, 2), dtype=mx.float16)[:, 0]
    mx.eval(strided)
    with pytest.raises(ValueError, match="unsupported_layout"):
        module.quantized_gemv(strided, w, s, b, bits=4, group_size=64)

    def fn(value):
        return module.quantized_gemv(value, w, s, b, bits=4, group_size=64)

    with pytest.raises((ValueError, RuntimeError), match="inference-only"):
        mx.grad(lambda value: mx.sum(fn(value)))(x)


def test_scoped_model_adapter_preserves_arrays_names_and_restores(gpu):
    mx, _ = gpu
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from mlx_one.mlxboost.g03 import G03Config, adapt_model

    model = nn.Sequential(nn.QuantizedLinear(128, 64, bias=True, group_size=64, bits=4))
    mx.eval(model.parameters())
    original = model.layers[0]
    before = dict(tree_flatten(model.parameters()))
    x = mx.random.normal((1, 128)).astype(mx.float16)
    model.set_dtype(mx.float16)
    before = dict(tree_flatten(model.parameters()))
    ref = model(x)
    mx.eval(ref)
    with adapt_model(
        model,
        config=G03Config(enabled=True, experimental=True),
        architecture="fixture",
        model_identity="a" * 64,
    ) as session:
        assert model.layers[0] is not original
        assert before.keys() == dict(tree_flatten(model.parameters())).keys()
        assert all(dict(tree_flatten(model.parameters()))[k] is v for k, v in before.items())
        out = model(x)
        mx.eval(out)
        assert bool(mx.allclose(out, ref, atol=1e-2, rtol=1e-2).item())
        matrix = model(mx.broadcast_to(x, (3, 128)))
        mx.eval(matrix)
        assert session.calls["mlx_reference_shape_dtype_layout"] > 0
        assert session.calls["quantized_gemv_q4"] > 0
    assert model.layers[0] is original
    with adapt_model(model, config=G03Config(enabled=True)) as report:
        assert report["reason"] == "missing_evidence" and model.layers[0] is original


def test_materialized_trace_excludes_lazy_unused_graphs(gpu):
    mx, module = gpu
    x = mx.ones((1, 128), dtype=mx.float16)
    w, s, b = mx.quantize(mx.ones((3, 128), dtype=mx.float16), bits=4, group_size=64)
    mx.eval(x, w, s, b)
    trace = module.GemvTrace()
    output = module.quantized_gemv(x, w, s, b, bits=4, group_size=64, trace=trace)
    assert trace.dispatches == 0
    mx.eval(output)
    mx.synchronize()
    assert trace.dispatches == 1
    mx.eval(output)
    assert trace.dispatches == 1
    other = module.GemvTrace()
    mx.eval(module.quantized_gemv(x, w, s, b, bits=4, group_size=64, trace=other))
    mx.synchronize()
    assert trace.dispatches == other.dispatches == 1


def test_adapter_restores_on_exception_and_allocates_no_dense_weight(gpu):
    mx, _ = gpu
    import mlx.nn as nn

    from mlx_one.mlxboost.g03 import G03Config, adapt_model

    model = nn.Sequential(nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=4))
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    original = model.layers[0]
    x = mx.ones((1, 4096), dtype=mx.float16)
    mx.eval(x)
    with pytest.raises(RuntimeError, match="cancelled"):
        with adapt_model(
            model,
            config=G03Config(enabled=True, experimental=True),
            architecture="fixture",
            model_identity="a" * 64,
        ) as session:
            mx.synchronize()
            active = mx.get_active_memory()
            mx.reset_peak_memory()
            mx.eval(model(x))
            mx.synchronize()
            # A dense FP16 weight would consume 16 MiB. Output-only execution
            # stays below 4 MiB including allocator/command bookkeeping.
            assert mx.get_peak_memory() - active < 4 * 1024**2
            assert session.report()["dispatch_calls"]["quantized_gemv_q4"] == 1
            raise RuntimeError("cancelled")
    assert model.layers[0] is original
