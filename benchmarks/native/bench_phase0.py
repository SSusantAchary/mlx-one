"""Reproducible demo measurements, never an inference acceleration claim."""

import argparse
from dataclasses import asdict
from functools import partial

from mlx_one.mlxboost.native import experimental_axpby, native_status, reference_axpby
from mlx_one.mlxboost.native.profiling import benchmark, environment, export_report, metal_capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 4096, 65536])
    parser.add_argument(
        "--dtypes", nargs="+", choices=["float16", "float32"], default=["float16", "float32"]
    )
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--capture")
    args = parser.parse_args()
    if any(not 1 <= n <= 4 * 1024**2 for n in args.lengths):
        parser.error("lengths must be 1..4194304")
    try:
        import mlx.core as mx
    except (ImportError, RuntimeError) as exc:
        path = export_report(
            args.output,
            dict(
                schema_version=1,
                scope="kernel",
                profiles={},
                skipped=["Metal unavailable: " + type(exc).__name__],
                environment=environment(),
            ),
        )
        print(path)
        return
    status = native_status()
    provenance = environment(mx)
    if args.capture:
        with metal_capture(args.capture, mx=mx):
            x = mx.ones((256,))
            mx.eval(experimental_axpby(x, x, enabled=True))
    for dtype in args.dtypes:
        for length in args.lengths:
            mx.random.seed(args.seed)
            x = mx.random.uniform(-1, 1, (length,)).astype(getattr(mx, dtype))
            y = mx.random.uniform(-1, 1, (length,)).astype(getattr(mx, dtype))
            mx.eval(x, y)
            functions = {"mlx_reference": partial(reference_axpby, x, y, 0.75, -0.25)}
            skipped, numerical = [], None
            if status["loadable"]:
                from mlx_one.mlxboost.native import request_for
                from mlx_one.mlxboost.native.capabilities import load_extension

                module = load_extension()
                # Resolve compatibility once; timed native call crosses Python/nanobind/C++/Metal.
                functions["mlxboost_native_experimental"] = partial(module.axpby, x, y, 0.75, -0.25)
                actual = functions["mlxboost_native_experimental"]()
                expected = functions["mlx_reference"]()
                mx.eval(actual, expected)
                tolerance = 1e-3 if dtype == "float16" else 1e-6
                numerical = dict(
                    max_abs_error=float(mx.max(mx.abs(actual - expected)).item()),
                    atol=tolerance,
                    rtol=tolerance,
                    passed=bool(
                        mx.allclose(actual, expected, atol=tolerance, rtol=tolerance).item()
                    ),
                    request=asdict(request_for(x, y, 0.75, -0.25)),
                )
                if not numerical["passed"]:
                    raise RuntimeError("native demo parity failed; refusing benchmark")
            else:
                skipped.append("native comparison: " + status["reason"])
            record = dict(
                schema_version=1,
                scope="kernel",
                operation="axpby",
                status="EXPERIMENTAL",
                environment=provenance,
                workload=dict(
                    shape=[length], dtype=dtype, batch=1, seed=args.seed, alpha=0.75, beta=-0.25
                ),
                numerical=numerical,
                profiles=benchmark(
                    functions, warmup=args.warmup, trials=args.trials, seed=args.seed, mx=mx
                ),
                skipped=skipped,
            )
            print(export_report(args.output, record))


if __name__ == "__main__":
    main()
