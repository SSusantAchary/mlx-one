"""Opt-in FP16 tiled paged prefill: source bounds and Metal parity fixtures."""

import os

import numpy as np
import pytest

from mlx_one.engine.paged_attention import tiled_kernel_source

if os.environ.get("MLX_ONE_RUN_MLX_TESTS") != "1":
    pytest.skip("set MLX_ONE_RUN_MLX_TESTS=1 on a Metal host", allow_module_level=True)

import mlx.core as mx

from mlx_one.engine.arena import SegmentedPageArena
from mlx_one.engine.paged import PagedKVCache
from mlx_one.engine.paged_attention import paged_attention


def _sdpa(q, k, v, positions, scale):
    heads = q.shape[1]
    kv_heads = k.shape[1]
    k = mx.repeat(k, heads // kv_heads, axis=1)
    v = mx.repeat(v, heads // kv_heads, axis=1)
    mask = mx.arange(k.shape[2])[None, :] <= mx.array(positions)[:, None]
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def _assert_rows_match(q, out, histories, positions, widths, scale):
    for row, (k, v) in enumerate(histories):
        width = widths[row]
        expected = _sdpa(mx.array(q[row:row + 1, :, :width]), k, v,
                         positions[row][:width], scale)
        mx.eval(expected)
        actual = np.array(out[row:row + 1, :, :width])
        np.testing.assert_allclose(actual, np.array(expected), atol=2e-3, rtol=2e-3)
        if width < out.shape[2]:
            assert np.all(np.array(out[row, :, width:]) == 0)


def _build(pool, lengths, dim, kv_heads, seed):
    rng = np.random.default_rng(seed)
    rows, histories = [], []
    for length in lengths:
        k = rng.normal(size=(1, kv_heads, length, dim)).astype(np.float16)
        v = rng.normal(size=k.shape).astype(np.float16)
        cache = PagedKVCache(pool, dtype="float16")
        cache.append(mx.array(k), mx.array(v))
        rows.append(cache)
        histories.append((mx.array(k), mx.array(v)))
    return rows, histories


def test_tiled_kernel_source_stays_within_binding_limit():
    names, source = tiled_kernel_source(64, 2, 11)
    assert len(names) <= 30
    assert "threadgroup float ksmem[D]" in source
    assert "threadgroup float vsmem[D]" in source
    assert "simd_shuffle_xor(dot, 16)" in source
    assert "threadgroup_barrier" in source
    with pytest.raises(ValueError, match="buffer binding limit"):
        tiled_kernel_source(64, 2, 12)


@pytest.mark.parametrize("dim,heads,kv_heads,lengths,widths", [
    (64, 2, 1, (259, 37), (3, 1)),
    (64, 4, 2, (259, 37), (3, 1)),
    (128, 2, 1, (545, 63), (5, 2)),
    (128, 4, 2, (600, 33), (4, 1)),
    (256, 2, 1, (300, 40), (3, 2)),
])
def test_tiled_prefill_ragged_partial_pages_match_sdpa(
        dim, heads, kv_heads, lengths, widths, monkeypatch):
    monkeypatch.setenv("MLX_ONE_PAGED_TILED_PREFILL", "1")
    pool = SegmentedPageArena(256 * 1024**2, block_tokens=32, retain_free=False)
    rows, histories = _build(pool, lengths, dim, kv_heads, seed=dim + heads)
    qlen = max(widths)
    rng = np.random.default_rng(7)
    q = rng.normal(size=(len(lengths), heads, qlen, dim)).astype(np.float16)
    positions = tuple(tuple(range(length - width, length)) + (0,) * (qlen - width)
                      for length, width in zip(lengths, widths, strict=True))
    scale = dim ** -0.5
    try:
        out = paged_attention(mx.array(q), rows, positions, widths, scale=scale)
        mx.eval(out)
        _assert_rows_match(q, out, histories, positions, widths, scale)
    finally:
        for row in rows:
            row.reset()


def test_tiled_prefill_shared_prefix_matches_sdpa(monkeypatch):
    monkeypatch.setenv("MLX_ONE_PAGED_TILED_PREFILL", "1")
    dim, heads, kv_heads = 64, 2, 1
    pool = SegmentedPageArena(64 * 1024**2, block_tokens=32, retain_free=False)
    rng = np.random.default_rng(11)
    prefix_k = rng.normal(size=(1, kv_heads, 32, dim)).astype(np.float16)
    prefix_v = rng.normal(size=prefix_k.shape).astype(np.float16)
    base = PagedKVCache(pool, dtype="float16")
    base.append(mx.array(prefix_k), mx.array(prefix_v))
    rows = [base.clone(), base.clone()]
    suffixes = []
    for row in rows:
        k = rng.normal(size=(1, kv_heads, 5, dim)).astype(np.float16)
        v = rng.normal(size=k.shape).astype(np.float16)
        row.append(mx.array(k), mx.array(v))
        suffixes.append((mx.array(k), mx.array(v)))
    histories = [(mx.concatenate((mx.array(prefix_k), k), axis=2),
                  mx.concatenate((mx.array(prefix_v), v), axis=2)) for k, v in suffixes]
    q = rng.normal(size=(2, heads, 2, dim)).astype(np.float16)
    positions = ((35, 36), (35, 36))
    widths = (2, 2)
    scale = dim ** -0.5
    try:
        out = paged_attention(mx.array(q), rows, positions, widths, scale=scale)
        mx.eval(out)
        _assert_rows_match(q, out, histories, positions, widths, scale)
    finally:
        for row in rows:
            row.reset()
        base.reset()


def test_tiled_prefill_disabled_uses_serial_fallback(monkeypatch):
    monkeypatch.delenv("MLX_ONE_PAGED_TILED_PREFILL", raising=False)
    dim, heads, kv_heads = 64, 2, 1
    pool = SegmentedPageArena(64 * 1024**2, block_tokens=32, retain_free=False)
    rows, histories = _build(pool, (259, 37), dim, kv_heads, seed=3)
    q = np.random.default_rng(5).normal(size=(2, heads, 3, dim)).astype(np.float16)
    positions = ((256, 257, 258), (36, 0, 0))
    widths = (3, 1)
    scale = dim ** -0.5
    try:
        out = paged_attention(mx.array(q), rows, positions, widths, scale=scale)
        mx.eval(out)
        _assert_rows_match(q, out, histories, positions, widths, scale)
    finally:
        for row in rows:
            row.reset()


@pytest.mark.parametrize("dim,heads,kv_heads,lengths,widths", [
    (64, 2, 1, (259, 37), (3, 1)),
    (128, 2, 1, (545, 63), (5, 2)),
    (256, 2, 1, (300, 40), (3, 2)),
])
def test_tiled_prefill_is_bitwise_identical_to_serial(
        dim, heads, kv_heads, lengths, widths, monkeypatch):
    pool = SegmentedPageArena(256 * 1024**2, block_tokens=32, retain_free=False)
    rows, _ = _build(pool, lengths, dim, kv_heads, seed=dim)
    qlen = max(widths)
    q = np.random.default_rng(9).normal(
        size=(len(lengths), heads, qlen, dim)).astype(np.float16)
    positions = tuple(tuple(range(length - width, length)) + (0,) * (qlen - width)
                      for length, width in zip(lengths, widths, strict=True))
    scale = dim ** -0.5
    try:
        monkeypatch.delenv("MLX_ONE_PAGED_TILED_PREFILL", raising=False)
        serial = paged_attention(mx.array(q), rows, positions, widths, scale=scale)
        mx.eval(serial)
        monkeypatch.setenv("MLX_ONE_PAGED_TILED_PREFILL", "1")
        tiled = paged_attention(mx.array(q), rows, positions, widths, scale=scale)
        mx.eval(tiled)
        assert np.array_equal(np.array(serial), np.array(tiled))
    finally:
        for row in rows:
            row.reset()


@pytest.mark.parametrize(("values", "positions", "expected"), [
    pytest.param((1.0, float("inf")), (0, 1), (1.0, float("inf")), id="masked-infinity"),
    pytest.param(tuple(range(64)), (63, 0), (31.5, 0.0), id="non-monotonic-positions"),
])
def test_tiled_prefill_respects_each_query_mask(values, positions, expected, monkeypatch):
    monkeypatch.setenv("MLX_ONE_PAGED_TILED_PREFILL", "1")
    pool = SegmentedPageArena(64 * 1024**2, block_tokens=32, retain_free=False)
    cache = PagedKVCache(pool, dtype="float16")
    shape = (1, 1, len(values), 64)
    keys = mx.zeros(shape, dtype=mx.float16)
    vals = mx.broadcast_to(mx.array(values, dtype=mx.float16).reshape(1, 1, -1, 1), shape)
    cache.append(keys, vals)
    try:
        q = mx.zeros((1, 1, 2, 64), dtype=mx.float16)
        out = paged_attention(q, [cache], [positions], [2], scale=0.125)
        np.testing.assert_array_equal(np.array(out[0, 0, :, 0]), expected)
    finally:
        cache.reset()


@pytest.mark.parametrize(("query_dtype", "layouts"), [
    pytest.param(mx.bfloat16, [("float16", None)], id="bf16-query"),
    pytest.param(mx.float16, [("bfloat16", None)], id="bf16-kv"),
    pytest.param(mx.float16, [("float16", None), ("float16", 8)], id="mixed-quantized-kv"),
])
def test_tiled_prefill_routes_unqualified_formats_to_serial(query_dtype, layouts, monkeypatch):
    def unexpected_tiled_kernel(*args):
        pytest.fail("tiled prefill requires FP16 queries and unquantized FP16 KV on every row")

    monkeypatch.setenv("MLX_ONE_PAGED_TILED_PREFILL", "1")
    monkeypatch.setattr("mlx_one.engine.paged_attention._tiled_kernel", unexpected_tiled_kernel)
    pool = SegmentedPageArena(64 * 1024**2, block_tokens=32, retain_free=False)
    rows = []
    try:
        for dtype, bits in layouts:
            row = PagedKVCache(pool, dtype=dtype, bits=bits)
            rows.append(row)
            row.append(mx.zeros((1, 1, 32, 64), dtype=mx.float16),
                       mx.ones((1, 1, 32, 64), dtype=mx.float16))
        q = mx.zeros((len(rows), 1, 2, 64), dtype=query_dtype)
        out = paged_attention(q, rows, [(30, 31)] * len(rows), [2] * len(rows), scale=0.125)
        np.testing.assert_array_equal(np.array(out.astype(mx.float32)), np.ones(out.shape))
    finally:
        for row in rows:
            row.reset()
