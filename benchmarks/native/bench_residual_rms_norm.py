"""Warmed, interleaved stock vs Metal residual add + RMSNorm benchmark.

Author: Susant Achary. Opt-in and experimental: it reports median, p95, maximum
numerical error, and the native dispatch count. It does not change any model
default and does not run a checkpoint.

Modes:
  pair   isolated two-output residual add + RMSNorm
  block  Llama post-attention block: residual add + RMSNorm + MLP + final add
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _p95(samples):
    ordered = sorted(samples)
    index = (len(ordered) - 1) * 0.95
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def _timed(fn, mx):
    mx.synchronize()
    started = time.perf_counter_ns()
    out = fn()
    if isinstance(out, tuple):
        mx.eval(*out)
    else:
        mx.eval(out)
    mx.synchronize()
    return (time.perf_counter_ns() - started) / 1e6


def _max_error(actual, expected, mx):
    return float(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))))


def _run_case(rows, args, mx, module, mlp, dt, eps):
    from mlx_one.mlxboost.native import (
        experimental_residual_rms_norm_pair,
        reference_residual_rms_norm_pair,
    )

    mx.random.seed(args.seed)
    x = mx.random.normal((rows, args.hidden_size)).astype(dt)
    residual = mx.random.normal((rows, args.hidden_size)).astype(dt)
    weight = mx.random.normal((args.hidden_size,)).astype(dt)
    mx.eval(x, residual, weight)
    trace = module.ResidualRmsNormTrace()

    def stock():
        summed, normed = reference_residual_rms_norm_pair(x, residual, weight, eps)
        return (summed, normed) if mlp is None else mx.add(summed, mlp(normed))

    def native():
        summed, normed = experimental_residual_rms_norm_pair(
            x,
            residual,
            weight,
            eps,
            enabled=True,
            threadgroup_size=args.threadgroup_size,
            trace=trace,
        )
        return (summed, normed) if mlp is None else mx.add(summed, mlp(normed))

    stock_out = stock()
    native_out = native()
    mx.eval(*stock_out, *native_out)
    if mlp is None:
        sum_error = _max_error(native_out[0], stock_out[0], mx)
        normed_error = _max_error(native_out[1], stock_out[1], mx)
        block_error = None
    else:
        sum_error = None
        normed_error = None
        block_error = _max_error(native_out, stock_out, mx)
    dispatched = trace.dispatches

    for _ in range(args.warmup):
        _timed(stock, mx)
        _timed(native, mx)

    stock_samples, native_samples = [], []
    for trial in range(args.trials):
        if trial % 2 == 0:
            stock_samples.append(_timed(stock, mx))
            native_samples.append(_timed(native, mx))
        else:
            native_samples.append(_timed(native, mx))
            stock_samples.append(_timed(stock, mx))

    stock_median = statistics.median(stock_samples)
    native_median = statistics.median(native_samples)
    return dict(
        mode=args.mode,
        rows=rows,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size if mlp is not None else None,
        dtype=args.dtype,
        threadgroup_size=args.threadgroup_size,
        stock_median_ms=stock_median,
        stock_p95_ms=_p95(stock_samples),
        native_median_ms=native_median,
        native_p95_ms=_p95(native_samples),
        speedup=stock_median / native_median,
        max_abs_error_sum=sum_error,
        max_abs_error_normed=normed_error,
        max_abs_error_block=block_error,
        native_dispatches=dispatched,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pair", "block"], default="block")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--intermediate-size", type=int, default=14336)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 128])
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--threadgroup-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import mlx.core as mx

    from mlx_one.mlxboost.native.capabilities import load_extension

    dt = getattr(mx, args.dtype)
    eps = 1e-5
    module = load_extension()
    mlp = None
    if args.mode == "block":
        from mlx_one.models.language.llama.reference_math import MLP

        mlp = MLP(
            SimpleNamespace(
                hidden_size=args.hidden_size,
                intermediate_size=args.intermediate_size,
                mlp_bias=False,
            )
        )
        mlp.set_dtype(dt)

    results = [_run_case(rows, args, mx, module, mlp, dt, eps) for rows in args.rows]

    header = (
        f"{'rows':>5} {'stock med':>10} {'stock p95':>10} {'metal med':>10} "
        f"{'metal p95':>10} {'speedup':>8} {'max err':>10} {'disp':>5}"
    )
    print(header)
    for r in results:
        error = r["max_abs_error_block"]
        if error is None:
            error = max(r["max_abs_error_sum"], r["max_abs_error_normed"])
        print(
            f"{r['rows']:>5} {r['stock_median_ms']:>10.4f} {r['stock_p95_ms']:>10.4f} "
            f"{r['native_median_ms']:>10.4f} {r['native_p95_ms']:>10.4f} "
            f"{r['speedup']:>8.3f} {error:>10.2e} {r['native_dispatches']:>5}"
        )

    if args.output:
        args.output.write_text(
            json.dumps(
                dict(
                    schema_version=1,
                    status="EXPERIMENTAL",
                    mode=args.mode,
                    dtype=args.dtype,
                    warmup=args.warmup,
                    trials=args.trials,
                    seed=args.seed,
                    results=results,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
