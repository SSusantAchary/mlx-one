"""Measure existing cache/index/SSD paths; add no new cache implementation."""

import gc
import json
import random
import statistics
import time
import tracemalloc
from pathlib import Path

from common import arguments, begin, finish, import_file, metrics


class EmptySnapshot:
    """Index-only fixture: zero KV payload, no memory-saving claim about tensors."""

    nbytes = 0

    def snapshot(self):
        return EmptySnapshot()

    def release(self):
        pass


def index_experiment(args):
    from mlx_one.engine.prefix_cache import PrefixCache

    rapid = import_file(
        args.run / "references/rapid-mlx/rapid_mlx/runtime/radix_index.py", "isolated_rapid_radix"
    )
    results = []
    for length in (128, 4096):
        for entries in (10, 100, 1000):
            prefix = tuple(range(length - 1))
            indexes = {}
            heap = {}
            tracemalloc.start()
            before = tracemalloc.get_traced_memory()[0]
            linear = PrefixCache(1024)
            for i in range(entries):
                linear.put(("isolated-fixture",), prefix + (100000 + i,), EmptySnapshot())
            heap["mlx_one_snapshot_scan"] = tracemalloc.get_traced_memory()[0] - before
            before = tracemalloc.get_traced_memory()[0]
            radix = rapid.RadixPrefixIndex()
            for i in range(entries):
                radix.insert(prefix + (100000 + i,))
            heap["rapid_radix"] = tracemalloc.get_traced_memory()[0] - before
            tracemalloc.stop()
            query = prefix + (100000 + entries - 1, 900000)
            indexes["mlx_one_snapshot_scan"] = lambda linear=linear, query=query: (
                linear.longest_prefix_tokens(("isolated-fixture",), query)
            )
            indexes["rapid_radix"] = lambda radix=radix, query=query: len(
                radix.longest_prefix(query)[0]
            )
            values = {name: [] for name in indexes}
            rng = random.Random(7)
            for _ in range(50):
                order = list(indexes)
                rng.shuffle(order)
                for name in order:
                    start = time.perf_counter_ns()
                    matched = indexes[name]()
                    values[name].append((time.perf_counter_ns() - start) / 1e6)
                    assert matched == length
            partial = prefix[: length // 2] + (999999,)
            partial_scan = linear.longest_prefix_tokens(("isolated-fixture",), partial)
            partial_radix, key = radix.longest_prefix(partial)
            results.append(
                dict(
                    entries=entries,
                    tokens=length,
                    samples_ms=values,
                    traced_python_heap_bytes=heap,
                    partial_match=dict(
                        scan_tokens=partial_scan,
                        radix_walk_tokens=len(partial_radix),
                        radix_terminal_key_found=key is not None,
                    ),
                    scope="Python index-only; no KV payload or GPU acceleration",
                )
            )
            print(
                "index",
                entries,
                length,
                {n: statistics.median(s) for n, s in values.items()},
                flush=True,
            )
    return results


def main():
    args = arguments(__doc__).parse_args()
    mx, record = begin(args, "cache-prefix")
    from mlx_one import CacheConfig, Engine
    from mlx_one.core.cache import QuantizedKVCache
    from mlx_one.engine.cache_manager import CacheManager
    from mlx_one.engine.observation import observe_request
    from mlx_one.engine.timing import RequestTiming
    from mlx_one.text.loading import load_text_model

    record["index_only"] = index_experiment(args)
    record.update(
        runtime=[],
        ssd=[],
        kv_storage=[],
        production_changes=False,
        numerical_qualification="NOT QUALIFIED: original reference cached/fresh gate remains "
        "failed",
    )
    checkpoint = json.loads(Path("local/mlxboost-g03/qwen25-q8-path.json").read_text())
    bundle = load_text_model(checkpoint["path"], revision=checkpoint["revision"], offline=True)
    mx.eval(bundle.model.parameters())
    record["checkpoint"] = checkpoint
    for context in (128, 4096):
        ids = bundle.tokenizer.encode("The history of local computing. " * (context + 1))[:context]
        prompt = bundle.tokenizer.decode(ids)
        assert len(bundle.tokenizer.encode(prompt)) == context
        assert context * bundle.model.config.vocab_size * 4 + mx.get_active_memory() < 8 * 1024**3
        engines = {
            name: Engine(
                bundle,
                inference_mode="reference_dense",
                cache_namespace="upstream-research",
                cache_config=CacheConfig(
                    prefix_cache_enabled=enabled,
                    memory_budget_bytes=8 * 1024**3,
                    prefix_cache_budget_bytes=256 * 1024**2,
                ),
            )
            for name, enabled in [("disabled", False), ("ram", True)]
        }

        def measure(engine, prompt=prompt):
            mx.synchronize()
            mx.reset_peak_memory()
            start = time.perf_counter()
            timing = RequestTiming(start)
            with observe_request(timing.observe):
                chunks = list(engine.stream(prompt, max_tokens=16, temperature=0, seed=7))
            mx.synchronize()
            stats = engine.runtime_stats()
            return dict(
                wall_ms=(time.perf_counter() - start) * 1000,
                **timing.summary(),
                prefill_ms=timing.forward_ms["prefill"],
                executed_prefill_tokens=timing.prefill_tokens,
                peak_mlx_bytes=mx.get_peak_memory(),
                token_ids=[c.token_id for c in chunks if c.token_id is not None],
                cache_stats=stats["cache_stats"],
                native_g03_dispatches=0,
                scope="existing Engine reference_dense request; full original G03 parity gate "
                "not replaced",
            )

        try:
            for engine in engines.values():
                measure(engine)
            samples = {name: [] for name in engines}
            rng = random.Random(7)
            for _ in range(5):
                names = list(engines)
                rng.shuffle(names)
                for name in names:
                    samples[name].append(measure(engines[name]))
            record["runtime"].append(
                dict(
                    context=context,
                    samples=samples,
                    tokens_equal=all(
                        a["token_ids"] == b["token_ids"]
                        for a, b in zip(samples["disabled"], samples["ram"], strict=True)
                    ),
                )
            )
        finally:
            for engine in engines.values():
                engine.close()

        # Separate SSD restore timing; no hidden lookup inside steady decode.
        runtime = CacheManager(
            bundle,
            CacheConfig(
                prefix_cache_enabled=True,
                memory_budget_bytes=8 * 1024**3,
                ssd_cache_directory=str(args.run / "ssd-probe" / str(context)),
                ssd_cache_budget_bytes=512 * 1024**2,
                ssd_staging_budget_bytes=512 * 1024**2,
            ),
        )
        donor = runtime.create_handle("donor")
        fp = runtime.fingerprint(namespace="upstream-ssd-research")
        result = bundle.model(mx.array([ids]), cache=donor.bundle.entries)
        mx.eval(result.logits)
        mx.synchronize()
        token = int(mx.argmax(result.logits[0, -1]).item())
        oracle_cache = donor.bundle.snapshot()
        expected = bundle.model(mx.array([[token]]), cache=oracle_cache.entries).logits
        mx.eval(expected)
        oracle_cache.release()
        start = time.perf_counter_ns()
        published = runtime.publish_prefix(donor, fp, tuple(ids))
        mx.synchronize()
        put_ms = (time.perf_counter_ns() - start) / 1e6
        runtime.clear_prefixes()
        samples = []
        try:
            for repeat in range(5):
                borrower = runtime.create_handle("borrower-" + str(repeat))
                mx.synchronize()
                start = time.perf_counter_ns()
                reused = runtime.adopt_prefix(borrower, fp, tuple(ids) + (token,))
                mx.eval([c.state() for c in borrower.bundle.entries])
                mx.synchronize()
                restore_ms = (time.perf_counter_ns() - start) / 1e6
                actual = bundle.model(mx.array([[token]]), cache=borrower.bundle.entries).logits
                samples.append(
                    dict(
                        tokens_reused=reused,
                        restore_ms=restore_ms,
                        continuation_vs_same_cached_path=metrics(actual, expected, mx),
                    )
                )
                runtime.release(borrower)
            record["ssd"].append(
                dict(
                    context=context,
                    published=published,
                    write_ms=put_ms,
                    samples=samples,
                    storage=runtime.cold_prefix.stats(),
                    scope="same-process fp16 cache restore; OS file cache warm/uncontrolled; "
                    "not RAM-rate streaming",
                )
            )
        finally:
            runtime.close()

        # One actual Qwen KV layer; account metadata and dense transient output.
        for bits in (None, 8, 4):
            mx.random.seed(7)
            k, v = [mx.random.normal((1, 2, context, 64)).astype(mx.float16) for _ in range(2)]
            mx.eval(k, v)
            cache = QuantizedKVCache(bits, bits)
            mx.synchronize()
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            keys, values = cache.update(k, v)
            mx.eval(keys, values)
            mx.synchronize()
            record["kv_storage"].append(
                dict(
                    context=context,
                    bits=bits or 16,
                    shape=[1, 2, context, 64],
                    logical_encoded_bytes=cache.nbytes,
                    allocated_encoded_bytes=cache.allocated_nbytes,
                    returned_dense_bytes=keys.nbytes + values.nbytes,
                    peak_extra_bytes=max(0, mx.get_peak_memory() - before),
                    key_error=metrics(keys, k, mx),
                    value_error=metrics(values, v, mx),
                    scope="one layer storage/transient diagnostic; not model-qualified KV "
                    "precision",
                )
            )
            cache.reset()
        print("runtime/cache context", context, "measured", flush=True)
    gc.collect()
    finish(args, record)


if __name__ == "__main__":
    main()
