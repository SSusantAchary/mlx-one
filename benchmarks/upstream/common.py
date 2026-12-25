"""Research-only evidence helpers; reuse F03 timing and F04 immutable records."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

from mlx_one.mlxboost.native.profiling import benchmark as benchmark
from mlx_one.mlxboost.native.profiling import environment
from mlx_one.mlxboost.native.registry import write_immutable


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--execute-gpu", action="store_true")
    return parser


def begin(args, name):
    if not args.execute_gpu:
        raise SystemExit("isolated experiment requires --execute-gpu and normal GPU approval")
    os.environ["MLX_ONE_NATIVE"] = os.environ["MLX_ONE_G03"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx

    assert mx.metal.is_available()
    from importlib.metadata import version

    assert version("mlx") == version("mlx-metal") == "0.32.2"
    record = dict(
        name=name,
        command=[sys.executable, *sys.argv],
        cwd=str(Path.cwd()),
        start_unix=time.time(),
        environment=environment(mx),
        explicit_environment=dict(MLX_ONE_G03="0", MLX_ONE_NATIVE="0", HF_HUB_OFFLINE="1"),
        runtime_approved=False,
        scope="isolated research, no model promotion",
    )
    record["experiment_sources_sha256"] = {
        p.name: sha(p) for p in Path(__file__).parent.glob("*.py")
    }
    return mx, record


def finish(args, record):
    record["elapsed_seconds"] = time.time() - record["start_unix"]
    record["exit_code"] = 0
    path = write_immutable(args.run / record["name"], record)
    with (args.run / "commands.jsonl").open("a") as journal:
        journal.write(
            json.dumps(
                {
                    k: record[k]
                    for k in (
                        "name",
                        "command",
                        "cwd",
                        "start_unix",
                        "elapsed_seconds",
                        "exit_code",
                        "explicit_environment",
                    )
                }
            )
            + "\n"
        )
    print("EVIDENCE", path, flush=True)
    return path


def metrics(actual, expected, mx):
    from mlx_one.inference_baseline import TOLERANCES

    mx.eval(actual, expected)
    mx.synchronize()
    dtype = str(expected.dtype).rsplit(".", 1)[-1]
    atol, rtol = TOLERANCES[dtype]
    delta = mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
    index = int(mx.argmax(delta.reshape(-1)).item())
    remainder, coordinate = index, []
    for dimension in reversed(actual.shape):
        coordinate.insert(0, remainder % dimension)
        remainder //= dimension
    return dict(
        dtype=dtype,
        shape=list(actual.shape),
        atol=atol,
        rtol=rtol,
        correct=bool(mx.allclose(actual, expected, atol=atol, rtol=rtol).item()),
        exact=bool(mx.all(actual == expected).item()),
        max_abs_error=float(mx.max(delta).item()),
        mean_abs_error=float(mx.mean(delta).item()),
        max_relative_error=float(
            mx.max(delta / mx.maximum(mx.abs(expected.astype(mx.float32)), 1e-12)).item()
        ),
        representative_coordinate=coordinate,
        actual_at_coordinate=float(actual.reshape(-1)[index].item()),
        expected_at_coordinate=float(expected.reshape(-1)[index].item()),
    )


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


class MarkedMetal:
    """Wrap an isolated source module's mx proxy; never patch the global MLX API.

    Each shader writes one extra uint32 output. Reading it after evaluating the
    returned graph proves actual GPU execution, rather than Python construction.
    The extra four bytes and instrumentation are disclosed in every result.
    """

    def __init__(self, mx):
        self.mx = mx
        self.markers = []
        self.sources = []

    def factory(self, **definition):
        source = definition["source"]
        definition = {
            **definition,
            "output_names": [*definition["output_names"], "execution_marker"],
            "source": "if (all(thread_position_in_grid == uint3(0))) "
            "{ execution_marker[0] = 1u; }\n" + source,
        }
        self.sources.append(
            dict(
                name=definition["name"],
                original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                marked_source_sha256=hashlib.sha256(definition["source"].encode()).hexdigest(),
            )
        )
        kernel = self.mx.fast.metal_kernel(**definition)

        def execute(**call):
            output = kernel(
                **{
                    **call,
                    "output_shapes": [*call["output_shapes"], (1,)],
                    "output_dtypes": [*call["output_dtypes"], self.mx.uint32],
                }
            )
            self.markers.append(output[-1])
            return output[:-1]

        return execute

    def proxy(self):
        owner = self

        class Fast:
            metal_kernel = staticmethod(owner.factory)

            def __getattr__(self, name):
                return getattr(owner.mx.fast, name)

        class Core:
            fast = Fast()

            def __getattr__(self, name):
                return getattr(owner.mx, name)

        return Core()

    def count(self):
        self.mx.eval(*self.markers)
        self.mx.synchronize()
        return sum(int(m.item()) for m in self.markers)
