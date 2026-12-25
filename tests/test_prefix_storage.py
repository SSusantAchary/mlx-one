"""Dense prefix storage budgets and independent ownership (no Metal required)."""

import numpy as np
import pytest
from test_cache_runtime import bundle, install_fake_mlx
from test_dense_batching import native as native

from mlx_one.core.cache import KVCache
from mlx_one.engine.cache import CacheBundle
from mlx_one.engine.cache_manager import CacheManager
from mlx_one.engine.cache_specs import CacheConfig
from mlx_one.engine.prefix_cache import PrefixCache


def donor(monkeypatch):
    install_fake_mlx(monkeypatch)
    cache = KVCache()
    values = np.ones((1, 2, 128, 64), dtype=np.float16)
    cache.update(values, values)
    return CacheBundle((cache,))


def test_compact_snapshot_two_owners_trim_and_release(monkeypatch):
    source = donor(monkeypatch)
    assert source.nbytes == 65536 and source.allocated_nbytes == 131072
    first, second = source.snapshot(), source.snapshot()
    assert first.nbytes == first.allocated_nbytes == second.allocated_nbytes == 65536
    assert not np.shares_memory(first.entries[0].keys, source.entries[0].keys)
    assert not np.shares_memory(first.entries[0].keys, second.entries[0].keys)
    source.release()
    assert first.trim(64)
    assert first.nbytes == 32768 and first.allocated_nbytes == 65536
    first.entries[0].update(np.zeros((1, 2, 1, 64), np.float16),
                            np.zeros((1, 2, 1, 64), np.float16))
    first.release()
    assert np.all(second.entries[0].state()[0] == 1)
    second.release()
    assert first.allocated_nbytes == second.allocated_nbytes == 0


@pytest.mark.parametrize("budget,accepted", [(0, False), (65535, False), (65536, True)])
def test_prefix_admission_and_final_cleanup(monkeypatch, budget, accepted):
    source = donor(monkeypatch)
    index = PrefixCache(budget)
    assert index.put(("tenant",), tuple(range(128)), source) is accepted
    assert index.retained_nbytes == (65536 if accepted else 0)
    index.clear()
    assert index.retained_nbytes == index.nbytes == 0
    assert source.offset == 128
    source.release()


def test_trimmed_storage_is_charged_and_lru_owner_survives(monkeypatch):
    source = donor(monkeypatch)
    index = PrefixCache(65536)
    assert index.put(("a",), tuple(range(128)), source)
    match = index.longest_prefix(("a",), tuple(range(64)) + (999,))
    assert match[0] == tuple(range(64))
    restored = match[1]
    assert restored.nbytes == 32768 and restored.allocated_nbytes == 65536
    assert index.put(("b",), tuple(range(128)), source)
    assert index.stats()["evictions"] == 1
    index.clear()
    assert np.all(restored.entries[0].state()[0] == 1)
    restored.release()
    source.release()


def test_manager_physical_bytes_charge_retained_prefix(tmp_path, monkeypatch):
    source = donor(monkeypatch)
    runtime = CacheManager(bundle(tmp_path), CacheConfig(prefix_cache_budget_bytes=65536))
    # Exercise a trimmed owned entry: logical bytes no longer describe capacity.
    assert runtime.snapshot_prefix.put(("a",), tuple(range(128)), source)
    entry = next(iter(runtime.snapshot_prefix._entries.values()))
    assert entry.cache.trim(64)
    stats = runtime.stats()
    assert runtime.snapshot_prefix.nbytes == 32768
    assert stats.prefix_bytes == stats.physical_bytes == stats.pinned_bytes == 65536
    runtime.close()
    source.release()
    assert runtime.stats().physical_bytes == 0


def test_maximum_safe_reuse_reports_only_bounded_metrics(native):
    from mlx_one.engine.observation import observe_request
    from mlx_one.engine.timing import RequestTiming

    runtime = CacheManager(native)
    fp = runtime.fingerprint(namespace="private")
    source = runtime.create_handle("source")
    native.model(np.array([[4, 5, 6, 7, 8]]), cache=source.bundle.entries)
    assert runtime.publish_prefix(source, fp, (4, 5, 6, 7, 8))
    for name, tokens, expected in (("same", (4, 5, 6, 7, 8), 4),
                                   ("divergent", (4, 5, 6, 9), 3),
                                   ("shorter", (4, 5), 1)):
        peer = runtime.create_handle(name)
        timing = RequestTiming(0)
        with observe_request(timing.observe):
            assert runtime.adopt_prefix(peer, fp, tokens) == expected
        metrics = timing.prefix_metrics
        assert metrics["matched_tokens"] == metrics["reused_tokens"] == expected
        assert metrics["effective_prefill_tokens"] == len(tokens) - expected
        assert metrics["prefix_lookup_ms"] >= 0
        assert metrics["retained_cache_bytes"] >= metrics["logical_cache_bytes"] > 0
        assert metrics["fallback_reason"] is None and metrics["cache_entry_count"] == 1
        assert peer.bundle.offset == expected
        runtime.release(peer)
    assert runtime.stats().prefix_tokens_reused == 8
    runtime.close()


@pytest.mark.parametrize("field", ["model_identity", "revision", "tokenizer_identity",
                                 "key_type", "value_type", "rope_identity", "namespace",
                                 "context_tokens", "template_identity", "execution_identity"])
def test_fingerprint_boundaries_reuse_zero(native, field):
    from dataclasses import replace

    runtime = CacheManager(native)
    fp = runtime.fingerprint(namespace="private")
    source = runtime.create_handle("source")
    native.model(np.array([[4, 5, 6]]), cache=source.bundle.entries)
    assert runtime.publish_prefix(source, fp, (4, 5, 6))
    peer = runtime.create_handle("peer")
    value = 42 if field == "context_tokens" else "other"
    assert runtime.adopt_prefix(peer, replace(fp, **{field: value}), (4, 5, 6, 7)) == 0
    assert peer.bundle.offset == 0
    runtime.close()


def test_cancelled_adoption_preserves_published_owner(native):
    from mlx_one.engine.observation import observe_request

    runtime = CacheManager(native)
    fp = runtime.fingerprint(namespace="private")
    source = runtime.create_handle("source")
    native.model(np.array([[4, 5, 6]]), cache=source.bundle.entries)
    assert runtime.publish_prefix(source, fp, (4, 5, 6))
    peer = runtime.create_handle("peer")
    events = []
    peer.metadata["cancelled"] = True
    with observe_request(events.append):
        assert runtime.adopt_prefix(peer, fp, (4, 5, 6, 7)) == 0
    assert events[0]["fallback_reason"] == "cancelled"
    runtime.release(peer)
    assert runtime.stats().prefix_entries == 1
    runtime.close()
