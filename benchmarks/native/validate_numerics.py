"""Retain actual native/reference numerical evidence without runtime promotion."""

import argparse

from mlx_one.mlxboost.native import reference_axpby
from mlx_one.mlxboost.native.capabilities import load_extension
from mlx_one.mlxboost.native.profiling import environment
from mlx_one.mlxboost.native.registry import write_immutable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    module = load_extension()
    import mlx.core as mx

    rows = []
    stream = mx.new_stream(mx.gpu)
    for dtype in ("float16", "float32"):
        tol = 1e-3 if dtype == "float16" else 1e-6
        for shape in ((), (0,), (1,), (63,), (64,), (65,), (257,), (2, 3), (4096,), (65537,)):
            for alpha, beta in ((0.75, -0.25), (0.1, 1.3), (-1.125, 0.03125)):
                mx.random.seed(7)
                x = mx.random.uniform(-2, 2, shape).astype(getattr(mx, dtype))
                y = mx.random.uniform(-2, 2, shape).astype(getattr(mx, dtype))
                mx.eval(x, y)
                for threads in (64, 128, 256):
                    expected = reference_axpby(x, y, alpha, beta, stream=stream)
                    actual = module.axpby(
                        x, y, alpha, beta, threadgroup_size=threads, stream=stream
                    )
                    mx.eval(actual, expected)
                    error = float(mx.max(mx.abs(actual - expected)).item()) if x.size else 0.0
                    passed = bool(mx.allclose(actual, expected, atol=tol, rtol=tol).item())
                    rows.append(
                        dict(
                            dtype=dtype,
                            shape=list(shape),
                            alpha=alpha,
                            beta=beta,
                            threadgroup_size=threads,
                            max_abs_error=error,
                            atol=tol,
                            rtol=tol,
                            passed=passed,
                            empty_comparison=not bool(x.size),
                        )
                    )
    record = dict(
        schema_version=1,
        scope="native_operator_numerics",
        seed=7,
        environment=environment(mx),
        cases=rows,
        passed=all(r["passed"] for r in rows),
        approved_for_runtime=False,
        status="EXPERIMENTAL",
    )
    print(write_immutable(args.output, record))
    if not record["passed"]:
        raise SystemExit("native numerical validation failed")


if __name__ == "__main__":
    main()
