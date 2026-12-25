"""Bounded R1 evidence: one offline model, one warmup, three request triplets.

Run with normally approved Metal access. No kernel tuning or model downloads.
"""

import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Existing JSON containing path/repo/revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-gpu", action="store_true")
    args = parser.parse_args()
    if not args.execute_gpu:
        parser.error("Metal execution requires --execute-gpu and normal permissions")
    os.environ.update(HF_HUB_OFFLINE="1", MLX_ONE_NATIVE="0", MLX_ONE_G03="0")
    import mlx.core as mx

    from mlx_one import CacheConfig, Engine
    from mlx_one.engine.cache_manager import CacheManager
    from mlx_one.engine.observation import observe_request
    from mlx_one.engine.parity import compare_logits
    from mlx_one.engine.timing import RequestTiming
    from mlx_one.inference_baseline import TOLERANCES
    from mlx_one.text.loading import load_text_model

    checkpoint = json.loads(args.checkpoint.read_text())
    bundle = load_text_model(checkpoint["path"], revision=checkpoint["revision"], offline=True)
    mx.eval(bundle.model.parameters())
    output_cap = 16
    common_count = min(4096, bundle.context_length - output_cap - 64)
    common = bundle.tokenizer.decode(bundle.tokenizer.encode(
        "The history of local computing. " * (common_count + 1))[:common_count])
    prompts = [common + "\nQuestion A: Explain local computing briefly.",
               common + "\nDifferent B: Describe unified memory briefly."]
    ids = [tuple(bundle.tokenizer.encode(prompt)) for prompt in prompts]
    shared = next((i for i, pair in enumerate(zip(*ids, strict=False)) if pair[0] != pair[1]),
                  min(map(len, ids)))
    assert shared >= common_count
    assert max(map(len, ids)) + output_cap <= bundle.context_length
    config = CacheConfig(memory_budget_bytes=8 * 1024**3,
                         prefix_cache_budget_bytes=256 * 1024**2)
    engine = Engine(bundle, inference_mode="reference_dense", cache_namespace="r1-evidence",
                    cache_config=config)

    def measure(prompt):
        gc.collect()
        mx.synchronize()
        mx.reset_peak_memory()
        started = time.perf_counter()
        timing = RequestTiming(started)
        with observe_request(timing.observe):
            chunks = list(engine.stream(prompt, max_tokens=output_cap, temperature=0, seed=7))
        mx.synchronize()
        stats = engine.runtime_stats()["cache_stats"]
        prefix = engine._cache_manager.snapshot_prefix.stats()
        record = dict(**timing.summary(), executed_prefill_tokens=timing.prefill_tokens,
                      prefill_ms=timing.forward_ms["prefill"],
                      wall_ms=(time.perf_counter() - started) * 1000,
                      peak_mlx_bytes=mx.get_peak_memory(),
                      logical_cache_bytes_after=prefix["logical_bytes"],
                      retained_cache_bytes_after=prefix["retained_bytes"],
                      cache_entry_count_after=prefix["entries"],
                      active_handles_after=stats["active_handles"],
                      reserved_bytes_after=stats["reserved_bytes"],
                      token_ids=[c.token_id for c in chunks if c.token_id is not None])
        assert record["executed_prefill_tokens"] == record["effective_prefill_tokens"]
        assert record["active_handles_after"] == record["reserved_bytes_after"] == 0
        return record

    samples = []
    try:
        measure(prompts[0])  # One warmup request, excluded.
        for repeat in range(3):
            engine._cache_manager.clear_prefixes()
            row = {"repeat": repeat + 1, "fresh": measure(prompts[0]),
                   "identical": measure(prompts[0]), "divergent": measure(prompts[1])}
            assert row["fresh"]["reused_tokens"] == 0
            assert row["identical"]["reused_tokens"] == len(ids[0]) - 1
            assert row["divergent"]["reused_tokens"] == shared
            row["identical_greedy_ids_equal"] = (
                row["fresh"]["token_ids"] == row["identical"]["token_ids"])
            samples.append(row)
            print(json.dumps({"repeat": repeat + 1, **{key: {
                "ttft_ms": row[key]["time_to_first_token_ms"],
                "reused": row[key]["reused_tokens"],
                "effective_prefill": row[key]["effective_prefill_tokens"]}
                for key in ("fresh", "identical", "divergent")}}), flush=True)
    finally:
        engine.close()

    # Small real-model control: compare the SAME cached computation route.
    # Then retain the independent fresh-vs-cached policy result without promotion.
    runtime = CacheManager(bundle, config)
    handles = []
    try:
        fp = runtime.fingerprint(namespace="r1-correctness")
        donor = runtime.create_handle("donor")
        handles.append(donor)
        tokens = ids[0][:128]
        result = bundle.model(mx.array([tokens]), cache=donor.bundle.entries)
        mx.eval(result.logits)
        assert runtime.publish_prefix(donor, fp, tokens)
        oracle = donor.bundle.snapshot()
        peer = runtime.create_handle("peer")
        handles.append(peer)
        suffix = (ids[0][128],)
        assert runtime.adopt_prefix(peer, fp, tokens + suffix) == len(tokens)
        expected = bundle.model(mx.array([suffix]), cache=oracle.entries).logits
        actual = bundle.model(mx.array([suffix]), cache=peer.bundle.entries).logits
        mx.eval(expected, actual)
        dtype = str(actual.dtype).rsplit(".", 1)[-1]
        atol, rtol = TOLERANCES[dtype]
        same_cached = compare_logits(expected, actual, atol=atol, rtol=rtol, mx=mx)
        assert same_cached["within_tolerance"] and same_cached["max_error"] == 0
        oracle.release()
        fresh = runtime.create_handle("fresh-control")
        handles.append(fresh)
        result = bundle.model(mx.array([tokens + suffix]), cache=fresh.bundle.entries)
        fresh_control = compare_logits(result.logits[:, -1:], actual,
                                       atol=atol, rtol=rtol, mx=mx)
        mismatch = runtime.create_handle("identity-mismatch")
        handles.append(mismatch)
        mismatch_reused = runtime.adopt_prefix(mismatch, replace(fp, namespace="other"),
                                               tokens + suffix)
        assert mismatch_reused == 0
    finally:
        runtime.close()
    summary = {key: {"median_ttft_ms": statistics.median(
        row[key]["time_to_first_token_ms"] for row in samples),
        "median_decode_tokens_per_second": statistics.median(
            row[key]["decode_tokens_per_second"] for row in samples),
        "max_peak_mlx_bytes": max(row[key]["peak_mlx_bytes"] for row in samples)}
        for key in ("fresh", "identical", "divergent")}
    sources = ("src/mlx_one/core/cache.py", "src/mlx_one/engine/cache_manager.py",
               "src/mlx_one/engine/prefix_cache.py", "src/mlx_one/engine/timing.py",
               "benchmarks/runtime_prefix_qualification.py")
    record = dict(milestone="R1", source_sha=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), source_state="working patch over HEAD",
        source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources},
        device=mx.device_info(), macos=platform.mac_ver()[0], mlx=version("mlx"),
        checkpoint=checkpoint, memory_budget_bytes=config.memory_budget_bytes,
        prefix_budget_bytes=config.prefix_cache_budget_bytes, warmup_requests=1, repeats=3,
        output_token_cap=output_cap, prompt_tokens=list(map(len, ids)), shared_tokens=shared,
        reduced_context_reason=None if common_count == 4096 else "model context limit",
        active_path="Engine.stream reference_dense; stock MLX GPU; dense RAM PrefixCache",
        native_g03_dispatches=0, custom_kernels_enabled=False,
        implemented=True, tested=True, performance_measured=True, qualified=False, blocked=False,
        summary=summary, samples=samples, same_cached_continuation=same_cached,
        small_fresh_cached_control=fresh_control, identity_mismatch_reused=mismatch_reused,
        numerical_status="NOT QUALIFIED: historical full-logit cached/fresh gate remains OPEN; "
                         "max abs 0.03515625, first divergence at q_proj before RoPE/KV update. "
                         "Small control and greedy agreement do not replace that gate.",
        caveats="TTFT comparisons are diagnostic existing cache reuse, not qualified model "
                "acceleration. Physical MLX allocation is not process/system RAM. "
                "Only M4 32 GiB measured; 8 GiB is configured budget, not an 8 GiB machine.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
