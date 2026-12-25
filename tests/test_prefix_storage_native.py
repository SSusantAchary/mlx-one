"""Opt-in Metal regression: NumPy cannot detect MLX full-slice aliasing."""

import gc
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("MLX_ONE_RUN_PREFIX_STORAGE") != "1",
                                reason="requires explicit local Metal execution")


def test_compact_prefix_real_backing_and_two_owner_cleanup():
    import mlx.core as mx

    from mlx_one.core.cache import KVCache
    from mlx_one.engine.cache import CacheBundle
    from mlx_one.engine.prefix_cache import PrefixCache

    def active():
        gc.collect()
        mx.synchronize()
        return mx.get_active_memory()

    baseline = active()
    values = mx.ones((1, 2, 128, 64), dtype=mx.float16)
    cache = KVCache()
    cache.update(values, values)
    mx.eval(cache.keys, cache.values)
    source = CacheBundle((cache,))
    assert source.nbytes == 65536 and source.allocated_nbytes == 131072
    index = PrefixCache(65536)
    assert index.put(("a",), tuple(range(128)), source)
    source.release()
    del source, values, cache
    assert active() - baseline == index.retained_nbytes == 65536
    match = index.longest_prefix(("a",), tuple(range(64)) + (999,))
    peer = match[1]
    mx.eval(*peer.entries[0].state())
    index.clear()
    assert active() - baseline == peer.allocated_nbytes == 65536
    assert peer.nbytes == 32768
    assert bool(mx.all(peer.entries[0].state()[0] == 1).item())
    peer.release()
    assert active() - baseline == 0
