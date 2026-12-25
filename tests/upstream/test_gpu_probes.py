"""Explicitly opted-in research tests; no production dispatch or registration."""

import importlib
import os
import sys
from pathlib import Path

import pytest

if os.environ.get("MLXBOOST_UPSTREAM_GPU_TESTS") != "1":
    pytest.skip("isolated upstream GPU probes require explicit opt-in", allow_module_level=True)


@pytest.fixture(scope="module")
def probe():
    import mlx.core as mx

    root = Path(os.environ["MLXBOOST_UPSTREAM_RUN"])
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/upstream"))
    sys.path.insert(0, str(root / "native-probe"))
    common = importlib.import_module("common")
    upstream = common.import_file(
        root / "references/mtplx/mtplx/verify_kernels.py", "test_isolated_mtplx"
    )
    marker = common.MarkedMetal(mx)
    upstream.mx = marker.proxy()
    yield mx, importlib.import_module("_upstream_probe"), upstream, marker, common
    sys.path.pop(0)
    sys.path.pop(0)


@pytest.mark.parametrize("rows", [4, 6])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("group", [32, 64, 128])
def test_verifier_unchanged_policy_and_gpu_marker(probe, rows, bits, dtype, group):
    mx, _, upstream, marker, common = probe
    mx.random.seed(7)
    x = mx.random.normal((rows, 256)).astype(getattr(mx, dtype))
    w, s, b = mx.quantize(
        (mx.random.normal((64, 256)) / 16).astype(getattr(mx, dtype)), bits=bits, group_size=group
    )
    ref = mx.quantized_matmul(x, w, scales=s, biases=b, bits=bits, group_size=group, transpose=True)
    fn = upstream.vk_qmm_m4 if rows == 4 else upstream.vk_qmm_m6
    y = fn(x, w, s, b, bits=bits, group_size=group)
    mx.eval(y, ref)
    mx.synchronize()
    assert common.metrics(y, ref, mx)["correct"]
    assert int(marker.markers[-1].item()) == 1
    marker.markers.clear()


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("group", [64, 128])
def test_omlx_lazy_counter_and_strict_input_rejection(probe, bits, dtype, group):
    mx, native, _, _, common = probe
    mx.random.seed(7)
    x = mx.random.normal((6, 256)).astype(getattr(mx, dtype))
    w, s, b = mx.quantize(
        (mx.random.normal((64, 256)) / 16).astype(getattr(mx, dtype)), bits=bits, group_size=group
    )
    mx.eval(x, w, s, b)
    trace = native.Trace()
    y = native.qmm(x, w, s, b, bits=bits, group_size=group, variant=4, trace=trace)
    assert trace.dispatches == 0
    ref = mx.quantized_matmul(x, w, scales=s, biases=b, bits=bits, group_size=group, transpose=True)
    mx.eval(y, ref)
    mx.synchronize()
    assert trace.dispatches == 1 and common.metrics(y, ref, mx)["correct"]
    with pytest.raises(ValueError, match="groups64/128"):
        native.qmm(x, w, s, b, bits=bits, group_size=32)
    strided = mx.ones((6, 512), dtype=getattr(mx, dtype))[:, ::2]
    mx.eval(strided)
    with pytest.raises(ValueError, match="strided"):
        native.qmm(strided, w, s, b, bits=bits, group_size=group, variant=4)


@pytest.mark.parametrize("width", [1, 31, 129, 896])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_two_output_residual_rounding_and_tails(probe, width, dtype):
    mx, _, _, marker, common = probe
    module = importlib.import_module("compare_fused_patterns")
    kernel = marker.factory(
        name="test_rounded_residual_rmsnorm",
        input_names=["x", "residual", "weight"],
        output_names=["summed", "out"],
        source=module.RESIDUAL_SOURCE,
    )
    mx.random.seed(7)
    x, r = [mx.random.normal((2, width)).astype(getattr(mx, dtype)) for _ in range(2)]
    w = mx.random.normal((width,)).astype(getattr(mx, dtype))
    expected_sum = x + r
    expected = mx.fast.rms_norm(expected_sum, w, 1e-6)
    summed, actual = kernel(
        inputs=[x, r, w],
        template=[("T", getattr(mx, dtype)), ("WIDTH", width)],
        grid=(128, 2, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(2, width)] * 2,
        output_dtypes=[getattr(mx, dtype)] * 2,
    )
    mx.eval(summed, actual, expected, expected_sum)
    mx.synchronize()
    assert common.metrics(summed, expected_sum, mx)["exact"]
    assert common.metrics(actual, expected, mx)["correct"]
    assert int(marker.markers[-1].item()) == 1
    marker.markers.clear()
