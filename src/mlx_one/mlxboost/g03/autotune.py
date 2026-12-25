"""Explicit, bounded G03 tuning; candidates remain unapproved even if targets pass."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

from mlx_one.mlxboost.native.capabilities import binary_sha256, load_extension, source_sha256
from mlx_one.mlxboost.native.profiling import benchmark, environment
from mlx_one.mlxboost.native.registry import digest_json, write_immutable

from . import reference_gemv, request_for
from .registry import qualified_kernel
from .schemas import THREADGROUPS, TOLERANCES


def tune_gemv(
    directory,
    *,
    bits,
    group_size=64,
    width=896,
    outputs=896,
    dtype="float16",
    trials=50,
    warmup=10,
    seed=7,
    memory_budget_bytes=64 * 1024**2,
    seconds=60,
):
    if (
        type(bits) is not int
        or bits not in {4, 8}
        or type(group_size) is not int
        or group_size not in {32, 64, 128}
        or dtype not in TOLERANCES
    ):
        raise ValueError("unsupported affine GEMV encoding/dtype")
    if (
        type(width) is not int
        or type(outputs) is not int
        or width < group_size
        or width % group_size
        or outputs < 1
        or width * outputs * 12 > memory_budget_bytes
        or not 0 < memory_budget_bytes <= 256 * 1024**2
        or not 0 < seconds <= 600
    ):
        raise ValueError("G03 shape/memory/time budget exceeded")
    module = load_extension()
    import mlx.core as mx

    started = time.monotonic()
    mx.random.seed(seed)
    x = (mx.random.normal((1, width)) / width**0.5).astype(getattr(mx, dtype))
    dense = mx.random.normal((outputs, width)).astype(getattr(mx, dtype))
    weight, scales, biases = mx.quantize(dense, bits=bits, group_size=group_size, mode="affine")
    mx.eval(x, weight, scales, biases)
    del dense  # Preparation only; custom inference never dequantizes a weight matrix.
    request = request_for(
        x, weight, scales, biases, bits=bits, group_size=group_size, module=module
    )
    limit = module.gemv_max_threads(x.dtype, bits, group_size)

    def reference():
        return reference_gemv(x, weight, scales, biases, bits=bits, group_size=group_size)

    expected = reference()
    mx.eval(expected)
    atol, rtol = TOLERANCES[dtype]
    record = dict(
        schema_version=1,
        milestone="G03",
        operation=request.operation,
        request=asdict(request),
        status="EXPERIMENTAL",
        approved_for_runtime=False,
        implementation_sha256=source_sha256(),
        binary_sha256=binary_sha256(),
        environment=environment(mx),
        seed=seed,
        atol_rtol=[atol, rtol],
        max_threads=limit,
        candidates=[],
        budgets=dict(bytes=memory_budget_bytes, seconds=seconds),
    )
    functions = {"mlx_reference": reference}
    traces = {}
    for threads in THREADGROUPS:
        row = dict(threadgroup_size=threads, correct=False)
        if threads > limit:
            row["reason"] = "unsupported_configuration"
        else:
            trace = module.GemvTrace()
            traces[threads] = trace

            def fn(threads=threads, trace=trace):
                return module.quantized_gemv(
                    x,
                    weight,
                    scales,
                    biases,
                    bits=bits,
                    group_size=group_size,
                    threadgroup_size=threads,
                    trace=trace,
                )

            actual = fn()
            mx.eval(actual)
            delta = mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
            row.update(
                max_abs_error=float(mx.max(delta).item()),
                mean_abs_error=float(mx.mean(delta).item()),
                correct=bool(mx.allclose(actual, expected, atol=atol, rtol=rtol).item()),
            )
            if row["correct"]:
                functions[str(threads)] = fn
            else:
                row["reason"] = "failed_parity"
        record["candidates"].append(row)
    profiles = benchmark(
        functions,
        warmup=warmup,
        trials=trials,
        seed=seed,
        mx=mx,
        budget_seconds=seconds - (time.monotonic() - started),
    )
    record["reference_profile"] = profiles["mlx_reference"]
    for row in record["candidates"]:
        if row["threadgroup_size"] in traces:
            row["materialized_gpu_dispatches"] = traces[row["threadgroup_size"]].dispatches
            row["counter_scope"] = "correctness call plus cold/warmup/measured evaluations"
        if str(row["threadgroup_size"]) in profiles:
            row["profile"] = profiles[str(row["threadgroup_size"])]
            row["speedup"] = profiles["mlx_reference"]["median_ms"] / row["profile"]["median_ms"]
            row["kernel_target_passed"] = qualified_kernel(profiles["mlx_reference"], row)
    ranked = sorted(
        [r for r in record["candidates"] if r.get("kernel_target_passed")],
        key=lambda r: (r["profile"]["median_ms"], r["threadgroup_size"]),
    )
    record["ranking"] = [r["threadgroup_size"] for r in ranked]
    record["elapsed_seconds"] = time.monotonic() - started
    path = write_immutable(directory, record)
    entries = []
    for row in ranked:
        identity = dict(
            request=asdict(request),
            binary_sha256=record["binary_sha256"],
            threadgroup_size=row["threadgroup_size"],
        )
        entries.append(
            dict(
                **identity,
                candidate_id=digest_json(identity),
                implementation_sha256=record["implementation_sha256"],
                evidence_sha256=path.stem,
                approved_for_runtime=False,
                performance_status="experimental",
                reviewed_by=None,
            )
        )
    proposal = write_immutable(
        Path(directory), dict(schema_version=1, milestone="G03", candidates=entries)
    )
    return path, proposal, record
