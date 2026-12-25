"""Qualify the dense SSD prefix tier in independent offline Metal processes."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from runtime_r2 import arguments, setup
from runtime_r4 import config

PREFIX = 4096
CHUNK = 512
DECODE = 8
NAMESPACE = "r4-restart-qualification"


def kv_digest(cache, boundary):
    import numpy as np

    from mlx_one.engine.transactions import component_tensors

    digest = hashlib.sha256()
    count = 0
    for layer in cache:
        for tensor in component_tensors(layer):
            array = np.ascontiguousarray(tensor[:, :, :boundary, :])
            digest.update(memoryview(array).cast("B"))
            count += 1
    return {"sha256": digest.hexdigest(), "tensors": count}


def prefill(mx, model, cache, tokens):
    from mlx_one.ops.logits import LogitsMode

    for start in range(0, len(tokens), CHUNK):
        output = model(mx.array([tokens[start:start + CHUNK]]), cache=cache,
                       logits_mode=LogitsMode.NO_LOGITS)
        mx.eval(output.last_hidden_state)


def continue_greedy(mx, model, cache, suffix):
    logits, ids = [], []
    for step in range(DECODE):
        current = suffix if step == 0 else (ids[-1],)
        row = model(mx.array([current]), cache=cache).logits[:, -1, :]
        mx.eval(row)
        logits.append(row)
        ids.append(mx.argmax(row, axis=-1).item())
    return mx.stack(logits), ids


def compare(mx, expected, actual):
    from mlx_one.engine.parity import compare_logits
    from mlx_one.inference_baseline import TOLERANCES

    atol, rtol = TOLERANCES[str(expected.dtype).rsplit(".", 1)[-1]]
    return compare_logits(expected, actual, atol=atol, rtol=rtol, mx=mx)


def worker(phase, checkpoint, work):
    from mlx_one.engine.cache_manager import CacheManager
    from mlx_one.p0_engine_qualification import exact_prompt

    started = time.perf_counter()
    mx, bundle, environment = setup(checkpoint)
    environment["checkpoint"].pop("path", None)
    runtime = CacheManager(bundle, config(work / "ssd"))
    model_ready_ms = (time.perf_counter() - started) * 1000
    fingerprint = runtime.fingerprint(namespace=NAMESPACE, prefill_chunk_tokens=CHUNK)
    assert fingerprint.cold_compatibility
    compatibility_sha256 = hashlib.sha256(fingerprint.cold_compatibility.encode()).hexdigest()
    prefix = tuple(bundle.tokenizer.encode(exact_prompt(bundle.tokenizer, PREFIX)))
    assert len(prefix) == PREFIX
    suffix = (315,)
    handle = runtime.create_handle(phase)
    cache = handle.bundle.entries
    try:
        if phase == "publish":
            prefill(mx, bundle.model, cache, prefix)
            cached = kv_digest(cache, PREFIX)
            divergent = kv_digest(cache, PREFIX - 1)
            mx.synchronize()
            mx.reset_peak_memory()
            begin = time.perf_counter()
            assert runtime.publish_prefix(handle, fingerprint, prefix)
            publish_ms = (time.perf_counter() - begin) * 1000
            write_peak = mx.get_peak_memory()
            expected, ids = continue_greedy(mx, bundle.model, cache, suffix)
            mx.save(str(work / "fresh.npy"), expected)
            result = {"environment": environment, "disk": runtime.cold_prefix.stats(),
                      "publish_ms": publish_ms, "publish_peak_mlx_bytes": write_peak,
                      "prefix_kv": cached, "divergent_prefix_kv": divergent,
                      "continuation_kv": kv_digest(cache, handle.bundle.offset),
                      "output_ids": ids}
        else:
            assert runtime.snapshot_prefix.stats()["entries"] == 0
            active_before = mx.get_active_memory()
            mx.reset_peak_memory()
            begin = time.perf_counter()
            reused = runtime.adopt_prefix(handle, fingerprint, prefix + suffix)
            mx.synchronize()
            restore_ms = (time.perf_counter() - begin) * 1000
            active_delta = mx.get_active_memory() - active_before
            peak = mx.get_peak_memory()
            assert reused == handle.bundle.offset == PREFIX
            assert handle.metadata["prefix_storage_tier"] == "ssd"
            retained = handle.bundle.allocated_nbytes
            cache = handle.bundle.entries
            cached = kv_digest(cache, PREFIX)
            actual, ids = continue_greedy(mx, bundle.model, cache, suffix)
            expected = mx.load(str(work / "fresh.npy"))
            parity = compare(mx, expected, actual)
            assert parity["max_error"] == 0 and parity["within_tolerance"]
            continuation = kv_digest(cache, handle.bundle.offset)
            runtime.release(handle)

            divergent = runtime.create_handle("divergent")
            other_token = (prefix[-1] + 1) % 1024
            assert other_token != prefix[-1]
            divergence = runtime.adopt_prefix(
                divergent, fingerprint, prefix[:-1] + (other_token,) + suffix)
            assert divergence == divergent.bundle.offset == PREFIX - 1
            divergent_kv = kv_digest(divergent.bundle.entries, divergence)
            runtime.release(divergent)

            fresh = runtime.create_handle("whole-prefill-control")
            whole_logits, whole_ids = continue_greedy(
                mx, bundle.model, fresh.bundle.entries, prefix + suffix)
            whole = {"logits": compare(mx, expected, whole_logits), "output_ids": whole_ids,
                     "continuation_kv": kv_digest(fresh.bundle.entries, fresh.bundle.offset)}
            runtime.release(fresh)
            result = {"reused_tokens": reused, "divergent_reused_tokens": divergence,
                      "restore_ms": restore_ms, "peak_mlx_bytes": peak,
                      "active_mlx_delta_bytes": active_delta, "retained_cache_bytes": retained,
                      "prefix_kv": cached, "divergent_prefix_kv": divergent_kv,
                      "continuation_kv": continuation, "output_ids": ids,
                      "same_schedule_logits": parity, "whole_prefill_control": whole,
                      "disk": runtime.cold_prefix.stats()}
    finally:
        runtime.close()
    stats = runtime.stats()
    assert stats.active_handles == stats.reserved_bytes == stats.physical_bytes == 0
    return {**result, "pid": os.getpid(), "hash_seed": os.environ["PYTHONHASHSEED"],
            "compatibility_sha256": compatibility_sha256, "ram_fingerprint": fingerprint.digest,
            "load_and_initialize_ms": model_ready_ms, "cleanup_verified": True}


def main():
    args = arguments()
    runs = {}
    with tempfile.TemporaryDirectory(prefix="mlx-one-r4-restart-") as directory:
        for phase, seed in (("publish", "41"), ("restart", "83")):
            result = subprocess.run(
                [sys.executable, __file__, phase, str(args.checkpoint), directory],
                env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True,
                check=False, text=True, timeout=120)
            if result.returncode:
                raise RuntimeError(result.stderr or result.stdout)
            runs[phase] = json.loads(result.stdout)
    publish, restart = runs.values()
    assert publish["pid"] != restart["pid"] and publish["hash_seed"] != restart["hash_seed"]
    assert publish["ram_fingerprint"] != restart["ram_fingerprint"]
    for field in ("compatibility_sha256", "prefix_kv", "divergent_prefix_kv",
                  "continuation_kv", "output_ids"):
        assert publish[field] == restart[field], field
    whole = restart["whole_prefill_control"]
    whole["output_matches"] = whole["output_ids"] == publish["output_ids"]
    whole["continuation_kv_matches"] = whole["continuation_kv"] == publish["continuation_kv"]
    receipt = {"prefix_tokens": PREFIX, "prefill_chunk_tokens": CHUNK, "output_tokens": DECODE,
               "status": "PASS", **runs}
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"Restart restored {restart['reused_tokens']} tokens in "
          f"{restart['restore_ms']:.2f} ms and matched {DECODE} greedy tokens.")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] in {"publish", "restart"}:
        print(json.dumps(worker(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))))
    else:
        main()
