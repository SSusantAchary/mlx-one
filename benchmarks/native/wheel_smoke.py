"""Run with a clean wheel interpreter from outside the repository."""

import argparse
import importlib.abc
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flavor", required=True, choices=["standard", "native"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    class NoMLX(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "mlx" or fullname.startswith("mlx."):
                raise AssertionError("eager backend import: " + fullname)

    guard = NoMLX()
    sys.meta_path.insert(0, guard)
    import mlx_one
    import mlx_one.mlxboost
    from mlx_one.mlxboost.native import NativeConfig, NativeKernelUnavailable, axpby, native_status

    assert Path(mlx_one.__file__).is_relative_to(Path(sys.prefix))
    assert "mlx.core" not in sys.modules
    sys.meta_path.remove(guard)
    status = native_status()
    report = dict(
        flavor=args.flavor,
        version=mlx_one.__version__,
        status=status,
        installed_from_wheel=True,
        eager_mlx_import=False,
    )
    import mlx.core as mx

    x = mx.arange(4096, dtype=mx.float32)
    out = axpby(x, x, 0.75, -0.25)
    mx.eval(out)
    assert bool(mx.all(out == 0.5 * x).item())
    report["reference_smoke"] = "PASS"
    if args.flavor == "native":
        assert status["loadable"], status
        from mlx_one.mlxboost.native import experimental_axpby

        actual = experimental_axpby(x, x, 0.75, -0.25, enabled=True)
        mx.eval(actual)
        assert bool(mx.allclose(actual, out).item())
        report["native_smoke"] = "PASS"
        fallback, decision = axpby(
            x, x, 0.75, -0.25, config=NativeConfig(True), return_decision=True
        )
        mx.eval(fallback)
        assert decision.backend == "mlx_reference" and decision.reason == "missing_evidence"
        assert bool(mx.allclose(fallback, out).item())
        try:
            axpby(x, x, config=NativeConfig(True, True))
        except NativeKernelUnavailable as exc:
            assert exc.reason == "missing_evidence"
        else:
            raise AssertionError("unqualified strict native request did not raise")
        report["opt_in_fallback"] = decision.reason
        report["strict_unqualified"] = "PASS"
    else:
        assert not status["installed"], status
        fallback, decision = axpby(
            x, x, 0.75, -0.25, config=NativeConfig(True), return_decision=True
        )
        mx.eval(fallback)
        assert bool(mx.all(fallback == out).item())
        assert decision.reason == "extension_unavailable"
        try:
            axpby(x, x, config=NativeConfig(True, True))
        except NativeKernelUnavailable as exc:
            assert exc.reason == "extension_unavailable"
        else:
            raise AssertionError("strict native request did not raise")
        report["opt_in_fallback"] = decision.reason
        report["strict_missing_extension"] = "PASS"
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
