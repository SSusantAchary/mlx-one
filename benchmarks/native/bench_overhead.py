"""Fresh-process import and disabled dispatcher overhead; no model claims."""

import argparse
import json
import subprocess
import sys
import time

from mlx_one.mlxboost.native.dispatcher import choose
from mlx_one.mlxboost.native.profiling import environment, summary
from mlx_one.mlxboost.native.registry import write_immutable
from mlx_one.mlxboost.native.schemas import KernelRequest, NativeConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--processes", type=int, default=10)
    args = parser.parse_args()
    if not 3 <= args.processes <= 50:
        parser.error("processes must be 3..50")
    samples = []
    code = """
import time, json, resource, sys
t=time.perf_counter_ns()
import mlx_one.mlxboost
baseline=(time.perf_counter_ns()-t)/1e6
rss_before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t=time.perf_counter_ns()
import mlx_one.mlxboost.native
native=(time.perf_counter_ns()-t)/1e6
rss_after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
assert 'mlx.core' not in sys.modules
print(json.dumps(dict(baseline_import_ms=baseline,incremental_native_import_ms=native,
                     incremental_peak_rss_bytes=rss_after-rss_before)))
"""
    for _ in range(args.processes):
        result = subprocess.run(
            [sys.executable, "-c", code], check=True, capture_output=True, text=True
        )
        samples.append(json.loads(result.stdout))
    request, config = KernelRequest(), NativeConfig()
    dispatch_samples = []
    for _ in range(30):
        started = time.perf_counter_ns()
        for _ in range(10000):
            choose(request, config)
        dispatch_samples.append((time.perf_counter_ns() - started) / 10000 / 1e6)
    record = dict(
        schema_version=1,
        scope="host_overhead",
        environment=environment(),
        import_processes=samples,
        disabled_dispatch=summary(dispatch_samples),
        notes="per-call times from batches of 10000; process startup excluded; "
        "existing model paths do not call this demo dispatcher",
    )
    print(write_immutable(args.output, record))


if __name__ == "__main__":
    main()
