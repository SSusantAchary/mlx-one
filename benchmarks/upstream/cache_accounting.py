"""Observe existing dense-prefix logical versus retained-allocation accounting."""

import gc

from common import arguments, begin, finish


def main():
    args = arguments(__doc__).parse_args()
    mx, record = begin(args, "cache-accounting")
    from mlx_one.core.cache import KVCache
    from mlx_one.engine.cache import CacheBundle
    from mlx_one.engine.prefix_cache import PrefixCache

    mx.synchronize()
    baseline = mx.get_active_memory()
    mx.random.seed(7)
    k, v = [mx.random.normal((1, 2, 128, 64)).astype(mx.float16) for _ in range(2)]
    cache = KVCache()
    cache.update(k, v)
    mx.eval(cache.keys, cache.values)
    logical, allocated = cache.nbytes, cache.allocated_nbytes
    shape = list(cache.keys.shape)
    index = PrefixCache(capacity_bytes=logical)
    accepted = index.put(("isolated-accounting",), tuple(range(128)), CacheBundle((cache,)))
    mx.eval([t for e in index._entries.values() for c in e.cache.entries for t in c.state()])
    cache.reset()
    del k, v, cache
    gc.collect()
    mx.synchronize()
    retained = sum(e.cache.allocated_nbytes for e in index._entries.values())
    record.update(
        shape=shape,
        logical_bytes=logical,
        allocated_array_bytes=allocated,
        prefix_capacity_bytes=index.capacity_bytes,
        put_accepted=accepted,
        reported_prefix_bytes=index.nbytes,
        retained_array_bytes=retained,
        measured_active_delta=mx.get_active_memory() - baseline,
        observation="snapshot index accepts logical-size capacity while retaining padded arrays",
        no_fix_applied=True,
        model_or_kernel_qualification=False,
    )
    index.clear()
    mx.synchronize()
    record["after_clear_active_delta"] = mx.get_active_memory() - baseline
    finish(args, record)


if __name__ == "__main__":
    main()
