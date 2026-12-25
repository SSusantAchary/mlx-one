"""Prepared-history R3 decode with the existing paged runner and strict small control."""

import json
import random
import time

from runtime_r2 import BUDGET, arguments, setup


def main():
    args = arguments()
    from mlx_one import CacheConfig
    from mlx_one.engine.batching import ForwardRequest
    from mlx_one.engine.cache import CacheBundle
    from mlx_one.engine.cache_manager import CacheManager
    from mlx_one.engine.modes import configure_execution_dtype, validate_mode
    from mlx_one.engine.paged import PagedRunner
    from mlx_one.engine.parity import compare_logits
    from mlx_one.engine.qualification import execution_parity
    from mlx_one.inference_baseline import TOLERANCES
    from mlx_one.ops.logits import LogitsMode
    from mlx_one.p1_decode import measure_decode

    mx, bundle, identity = setup(args.checkpoint)
    configure_execution_dtype(bundle, "float16")
    modes = {"dense": "f16", "paged_f16": "f16", "paged_q8": "q8_0", "paged_q4": "q4_0"}
    page_tokens = 128
    runner = PagedRunner()
    records, controls, blocked = [], {}, []

    def manager(mode):
        precision = modes[mode]
        runtime = CacheManager(bundle, CacheConfig(
            backend="dense" if mode == "dense" else "paged",
            block_size_tokens=page_tokens, memory_budget_bytes=BUDGET,
            prefix_cache_enabled=False, key_type=precision, value_type=precision))
        # Quantized cache is deliberately exercised through the existing harness-only gate.
        runtime.harness_only = True
        if mode != "dense":
            validate_mode(bundle, runtime.plan, "paged")
        return runtime

    def request(runtime, handle, ids, phase, *, all_logits=False):
        return ForwardRequest(bundle, ids, handle.bundle.entries, phase, ids,
                              runtime, handle, request_id=handle.request_id,
                              return_all_logits=all_logits)

    def dense_handle(runtime, name):
        handle = runtime.create_handle(name)
        handle.bundle.release()
        handle.bundle = CacheBundle(tuple(bundle.model.make_cache()))
        return handle

    seed = tuple(bundle.tokenizer.encode("The history of local computing. " * 1600))
    forced = tuple(bundle.tokenizer.encode(" A deterministic continuation. Keep going."))[:8]
    atol, rtol = TOLERANCES["float16"]
    short = seed[:129]
    dense = manager("dense")
    try:
        handle = dense_handle(dense, "strict-oracle")
        expected = bundle.model(mx.array([short]), cache=handle.bundle.entries).logits
        mx.eval(expected)
        for mode in tuple(modes)[1:]:
            rt = manager(mode)
            precision = modes[mode]
            try:
                peer = rt.create_handle(
                    "strict-candidate", key_type=precision, value_type=precision)
                result = runner.execute((request(rt, peer, short, "prefill", all_logits=True),))
                strict = compare_logits(expected, result.logits[0], atol=atol, rtol=rtol, mx=mx)
                panel = execution_parity(bundle, mode="paged", batch_size=1,
                    prompt=bundle.tokenizer.decode(short), count=2, page_tokens=page_tokens,
                    cache_type=precision)
                components = panel["component_comparisons"]
                controls[mode] = {
                    "full_prefill_logits": strict, "full_logit_shape": list(expected.shape),
                    "dtype": str(expected.dtype), "atol": atol, "rtol": rtol,
                    "oracle_status": panel["status"], "forced_logits": panel["comparisons"],
                    "state_tensors_checked": len(components),
                    "max_state_error": max(c["max_error"] for c in components),
                    "state_failures_under_fp16_policy": sum(
                        not c["within_tolerance"] for c in components),
                    "precision_scope": "exact FP16 storage" if precision == "f16" else
                    "approximate compressed storage; FP16 oracle is a diagnostic only"}
                print("strict", mode, strict, flush=True)
            finally:
                rt.close()
    finally:
        dense.close()

    def decode_once(mode, source, context, *, warmup=False):
        runtime = manager(mode)
        precision = modes[mode]
        try:
            handle = runtime.create_handle("prepared", key_type=precision, value_type=precision)
            started = time.perf_counter()
            if mode == "dense":
                handle.bundle.release()
                handle.bundle = source.snapshot()
                mx.eval(*(t for c in handle.bundle.entries for t in c.state()))
            else:
                for target, original in zip(handle.bundle.entries, source.entries, strict=True):
                    target.append(*original.state())
            mx.synchronize()
            preparation_ms = (time.perf_counter()-started)*1000
            physical_before = runtime.stats().physical_bytes
            assert 0 < physical_before < BUDGET
            prepared = runtime.block_pool.stats() if mode != "dense" else {}
            mx.reset_peak_memory()
            baseline = mx.get_active_memory()
            traces = []

            def step(index):
                ids = (forced[index],)
                if mode == "dense":
                    output = bundle.model(mx.array([ids]), cache=handle.bundle.entries)
                    mx.eval(output.logits)
                else:
                    runner.execute((request(runtime, handle, ids, "decode"),))
                    trace = runner.last_trace
                    traces.append({key: trace[key] for key in (
                        "direct_attention_calls", "history_materializations", "conversion_bytes",
                        "kernel_version", "synchronized_kernel_dispatch_ms",
                        "transient_reserved_bytes")})
                return 1

            timing = measure_decode(step, 1 if warmup else len(forced), synchronize=mx.synchronize)
            final = runtime.stats()
            assert final.physical_bytes < BUDGET
            assert handle.bundle.offset == context + timing["interval_tokens"]
            if traces:
                assert all(t["direct_attention_calls"] == len(handle.bundle.entries)
                           and t["history_materializations"] == t["conversion_bytes"] == 0
                           for t in traces)
            return dict(mode=mode, preparation_ms=preparation_ms, **timing,
                        kv_payload_bytes=prepared.get("page_payload_bytes", source.nbytes),
                        kv_retained_bytes=physical_before,
                        final_kv_retained_bytes=final.physical_bytes,
                        table_bytes=prepared.get("table_bytes", 0),
                        arena_unused_bytes=prepared.get("unused_segment_bytes", 0),
                        mlx_peak_bytes=mx.get_peak_memory(),
                        mlx_active_before=baseline,
                        peak_above_prepared_baseline_bytes=mx.get_peak_memory()-baseline,
                        dispatch=traces)
        finally:
            runtime.close()
            stats = runtime.stats()
            assert stats.active_handles == stats.physical_bytes == stats.reserved_bytes == 0

    rng = random.Random(17)
    warmup = True
    for context in (4096, 8192):
        if context + len(forced) > bundle.context_length or len(seed) < context:
            blocked.append(dict(context=context, reason="checkpoint or fixture context limit"))
            continue
        dense = manager("dense")
        try:
            handle = dense_handle(dense, "history")
            forecast = dense.estimate_growth(handle, prompt_tokens=context, max_new_tokens=8)
            if forecast > BUDGET:
                blocked.append(dict(context=context, reason="configured cache budget"))
                continue
            # Long preparation projects no vocabulary logits on intermediate chunks.
            for start in range(0, context, 512):
                mode = LogitsMode.LAST_ONLY if start+512 >= context else LogitsMode.NO_LOGITS
                result = bundle.model(mx.array([seed[start:start+512]]),
                                      cache=handle.bundle.entries, logits_mode=mode)
                mx.eval(result.last_hidden_state,
                        *(t for c in handle.bundle.entries for t in c.state()))
            if warmup:
                for route in modes:
                    decode_once(route, handle.bundle, context, warmup=True)
                warmup = False
            for repeat in range(3):
                order = list(modes)
                rng.shuffle(order)
                rows = [decode_once(route, handle.bundle, context) for route in order]
                records.append(dict(context=context, repeat=repeat+1, order=order, routes=rows))
                print(context, repeat+1, {r["mode"]: round(r["tokens_per_second"], 3)
                                         for r in rows}, flush=True)
        finally:
            dense.close()
    spec = bundle.model.config
    args.output.write_text(json.dumps(dict(**identity, source="d1a91ed plus working tree",
        workload="B1 forced-token decode from identical reference-prepared histories",
        kv_heads=spec.num_key_value_heads, query_heads=spec.num_attention_heads,
        head_dim=spec.hidden_size//spec.num_attention_heads, layers=spec.num_hidden_layers,
        rope_theta=spec.rope_theta, page_tokens=page_tokens, forced_steps=len(forced),
        repeats=3, short_controls=controls, samples=records, blocked_contexts=blocked,
        cleanup_verified=True, production_enabled=False,
        compressed_kv_quality_qualified=False), indent=2)+"\n")


if __name__ == "__main__":
    main()
