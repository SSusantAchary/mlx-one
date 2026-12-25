"""Fresh-process demo startup, initialization and first operation, recorded separately."""

import argparse
import json
import subprocess
import sys

from mlx_one.mlxboost.native.registry import write_immutable

CHILD = """
import json, sys, time
t=time.perf_counter_ns()
from mlx_one.mlxboost.native import reference_axpby
from mlx_one.mlxboost.native.capabilities import load_extension
from mlx_one.mlxboost.native.profiling import environment
namespace_ms=(time.perf_counter_ns()-t)/1e6
backend=sys.argv[1]
t=time.perf_counter_ns()
if backend == 'native':
    module=load_extension()
    import mlx.core as mx
else:
    import mlx.core as mx
mx.synchronize()
initialization_ms=(time.perf_counter_ns()-t)/1e6
t=time.perf_counter_ns()
x=mx.ones((65536,),dtype=mx.float32);y=-x
mx.eval(x,y);mx.synchronize()
input_preparation_ms=(time.perf_counter_ns()-t)/1e6
t=time.perf_counter_ns()
out=module.axpby(x,y,.75,-.25) if backend == 'native' else reference_axpby(x,y,.75,-.25)
mx.eval(out);mx.synchronize()
first_operation_ms=(time.perf_counter_ns()-t)/1e6
assert bool(mx.allclose(out,x).item())
print(json.dumps(dict(backend=backend,namespace_import_ms=namespace_ms,
initialization_ms=initialization_ms,input_preparation_ms=input_preparation_ms,
first_operation_ms=first_operation_ms,correct=True,environment=environment(mx))))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    for _ in range(3):
        for backend in ("reference", "native"):
            result = subprocess.run(
                [sys.executable, "-c", CHILD, backend], check=True, capture_output=True, text=True
            )
            rows.append(json.loads(result.stdout))
    record = dict(
        schema_version=1,
        scope="demo_fresh_process_startup",
        samples=rows,
        shape=[65536],
        dtype="float32",
        alpha=0.75,
        beta=-0.25,
        notes="namespace import excludes process launch; native initialization includes "
        "integrity checks and backend load; first operation includes pipeline setup "
        "if needed; OS/driver caches and thermals uncontrolled; no model load",
        approved_for_runtime=False,
    )
    print(write_immutable(args.output, record))


if __name__ == "__main__":
    main()
