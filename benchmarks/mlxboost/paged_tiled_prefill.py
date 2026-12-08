"""Microbenchmark the opt-in FP16 tiled paged prefill kernel.

The script builds synthetic paged KV histories for the Qwen2.5-0.5B attention
shape, runs the production ``paged_attention`` dispatch with the tiled flag off
and on, and records wall time plus MLX peak memory.  It is a kernel-level
comparison; full-model TTFT and greedy parity are measured by the HTTP
qualification harness.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from mlx_one.engine.arena import SegmentedPageArena  # noqa: E402
from mlx_one.engine.paged import PagedKVCache  # noqa: E402
from mlx_one.engine.paged_attention import paged_attention  # noqa: E402


def build_rows(pool, context, parallel, dim, kv_heads, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(parallel):
        keys = rng.normal(size=(1, kv_heads, context, dim)).astype(np.float16)
        values = rng.normal(size=keys.shape).astype(np.float16)
        cache = PagedKVCache(pool, dtype="float16")
        cache.append(mx.array(keys), mx.array(values))
        rows.append(cache)
    return rows


def measure(rows, context, parallel, dim, heads, scale, runs, tiled):
    os.environ["MLX_ONE_PAGED_TILED_PREFILL"] = "1" if tiled else "0"
    rng = np.random.default_rng(101)
    queries = mx.array(rng.normal(
        size=(parallel, heads, context, dim)).astype(np.float16))
    positions = tuple(tuple(range(context)) for _ in range(parallel))
    widths = (context,) * parallel
    # Compile and warm the selected kernel before timing.
    warm = paged_attention(queries, rows, positions, widths, scale=scale)
    mx.eval(warm)
    reset_peak = getattr(mx, "reset_peak_memory", mx.metal.reset_peak_memory)
    get_peak = getattr(mx, "get_peak_memory", mx.metal.get_peak_memory)
    samples = []
    peaks = []
    for _ in range(runs):
        reset_peak()
        started = time.perf_counter()
        result = paged_attention(queries, rows, positions, widths, scale=scale)
        mx.eval(result)
        samples.append((time.perf_counter() - started) * 1000)
        peaks.append(get_peak())
    return {
        "tiled": tiled,
        "context": context,
        "parallel": parallel,
        "runs": runs,
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
        "peak_memory_bytes": max(peaks),
        "output_checksum": float(mx.sum(result.astype(mx.float32)).item()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--parallels", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=14)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scale = args.dim ** -0.5
    results = []
    for context in args.contexts:
        for parallel in args.parallels:
            pool = SegmentedPageArena(2**63 - 1, block_tokens=32, retain_free=False)
            rows = build_rows(pool, context, parallel, args.dim, args.kv_heads,
                              seed=context + parallel)
            try:
                for tiled in (False, True):
                    result = measure(rows, context, parallel, args.dim, args.heads,
                                     scale, args.runs, tiled)
                    results.append(result)
                    print(json.dumps(result), flush=True)
            finally:
                for row in rows:
                    row.reset()
                pool.clear()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "model_shape": {"dim": args.dim, "heads": args.heads,
                        "kv_heads": args.kv_heads},
        "hardware": "Apple M4, 32 GiB",
        "mlx": mx.__version__,
        "results": results,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
