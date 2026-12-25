"""Only affected operations; no checkpoint or model qualification is implied."""

import importlib.util
import os
from pathlib import Path

import pytest

if os.environ.get("MLXBOOST_MOE_GPU_TESTS") != "1":
    pytest.skip("isolated MoE prototype requires explicit GPU opt-in", allow_module_level=True)


@pytest.fixture(scope="module")
def port():
    path = Path(__file__).resolve().parents[2] / "benchmarks/moe_port/combine.py"
    spec = importlib.util.spec_from_file_location("isolated_moe_combine", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(port, experts, weights):
    mx = port.mx
    from mlx_one.inference_baseline import TOLERANCES

    with port.CombinePrototype(enabled=True) as session:
        out = session(experts, weights)
        assert session.dispatches == 0
        expected = port.reference(experts, weights)
        mx.eval(out, expected)
        mx.synchronize()
        assert session.read_markers_after_eval() == 1
        atol, rtol = TOLERANCES[str(expected.dtype).split(".")[-1]]
        assert out.shape == expected.shape and out.dtype == expected.dtype
        assert bool(mx.allclose(out, expected, atol=atol, rtol=rtol).item())
        assert session.read_markers_after_eval() == 1


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("width", [1, 31, 2048, 2049])
def test_same_dtype_product_sum_and_tails(port, dtype, width):
    mx = port.mx
    mx.random.seed(7)
    x = mx.random.normal((1, 1, 4, width)).astype(getattr(mx, dtype))
    w = mx.softmax(mx.random.normal((1, 1, 4)), axis=-1).astype(getattr(mx, dtype))
    check(port, x, w)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_strided_broadcast_reverse_and_cancellation(port, dtype):
    mx = port.mx
    kind = getattr(mx, dtype)
    x = mx.broadcast_to(mx.array([10000, 1, -10000, 0.125], dtype=kind)[None, :, None], (1, 4, 62))[
        :, :, ::2
    ]
    w = mx.array([[0.5, 0.5, 0.5, 0.5]], dtype=kind)[:, ::-1]
    check(port, x, w)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("normalize", [False, True])
def test_stock_sigmoid_router_ties_bias_order_weights_unchanged(port, dtype, normalize):
    mx = port.mx
    kind = getattr(mx, dtype)
    logits = mx.zeros((1, 64), dtype=kind)  # Deliberate score ties.
    bias = mx.arange(64, dtype=mx.float32) % 3
    probabilities = mx.sigmoid(logits)
    indices = mx.stop_gradient(
        mx.argpartition(-(probabilities.astype(mx.float32) + bias), kth=3, axis=-1)[..., :4]
    )
    scores = mx.take_along_axis(probabilities, indices, axis=-1)
    if normalize:
        scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-6)
    scores = (scores * 1.7).astype(kind)
    all_experts = mx.arange(64 * 31).reshape(1, 64, 31).astype(kind) / 2048
    selected = mx.take_along_axis(all_experts, indices[..., None], axis=-2)
    mx.eval(indices, scores, selected)
    before_indices, before_scores = indices.tolist(), scores.tolist()
    check(port, selected, scores)
    assert indices.tolist() == before_indices and scores.tolist() == before_scores


def test_disabled_shape_dtype_stream_fallback_and_exception_lifecycle(port, monkeypatch):
    mx = port.mx
    x, w = mx.ones((1, 4, 31), dtype=mx.float16), mx.ones((1, 4), dtype=mx.float16)
    with monkeypatch.context() as patch:
        patch.setattr(mx, "device_info", lambda: pytest.fail("disabled path probed hardware"))
        disabled = port.CombinePrototype()
        mx.eval(disabled(x, w))
        assert disabled.dispatches == 0 and disabled.calls["prototype_disabled"] == 1
    with pytest.raises(RuntimeError, match="caller failure"):
        with port.CombinePrototype(enabled=True) as session:
            out = session(x, w)
            mx.eval(out)
            assert session.read_markers_after_eval() == 1
            raise RuntimeError("caller failure")
    assert session.closed and not session._markers
    mx.eval(session(x, w))
    assert session.dispatches == 1 and session.calls["prototype_disabled"] == 1
    for shape, dtype in [
        ((2, 4, 31), mx.float16),
        ((1, 2, 31), mx.float16),
        ((1, 4, 4097), mx.float16),
        ((1, 4, 31), mx.float32),
    ]:
        experts = mx.ones(shape, dtype=dtype)
        weights = mx.ones(shape[:-1], dtype=dtype)
        fallback = port.CombinePrototype(enabled=True)
        actual, expected = fallback(experts, weights), port.reference(experts, weights)
        mx.eval(actual, expected)
        assert bool(mx.all(actual == expected).item())
        assert fallback.last_decision.backend == "mlx_reference" and fallback.dispatches == 0
    fallback = port.CombinePrototype(enabled=True)
    mx.eval(fallback(x, w, stream=mx.cpu))
    assert fallback.calls["unsupported_stream"] == 1 and fallback.dispatches == 0


def test_mixed_dtype_and_unmeasured_backend_use_reference(port):
    mx = port.mx
    x = mx.ones((1, 4, 31), dtype=mx.float16)
    w = mx.ones((1, 4), dtype=mx.float32)
    with port.CombinePrototype(enabled=True) as session:
        out = session(x, w)
        mx.eval(out)
        assert out.dtype == mx.float32 and session.calls["unsupported_dtype"] == 1
    with port.CombinePrototype(enabled=True) as session:
        session._device_ok = False
        mx.eval(session(x, w.astype(mx.float16)))
        assert session.calls["unsupported_backend"] == 1 and session.dispatches == 0


def test_discarded_graphs_are_not_dispatches_and_trace_is_bounded(port):
    mx = port.mx
    x, w = mx.ones((1, 4, 31), dtype=mx.float16), mx.ones((1, 4), dtype=mx.float16)
    with port.CombinePrototype(enabled=True) as session:
        for _ in range(65):
            session(x, w)
        assert session.dispatches == 0 and len(session._markers) == 64
        assert session.calls["trace_capacity"] == 1
    assert not session._markers
