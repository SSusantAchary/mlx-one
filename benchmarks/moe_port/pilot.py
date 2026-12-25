"""One three-pair MoE combine pilot; never downloads or patches a model."""

import argparse
import hashlib
import json
from pathlib import Path

from combine import CombinePrototype, mx, reference

from mlx_one.inference_baseline import TOLERANCES
from mlx_one.mlxboost.native.profiling import benchmark, environment
from mlx_one.mlxboost.native.registry import write_immutable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-gpu", action="store_true")
    args = parser.parse_args()
    if not args.execute_gpu:
        parser.error("requires --execute-gpu and normal GPU execution approval")
    mx.random.seed(7)
    x = mx.random.normal((1, 4, 2048)).astype(mx.float16)
    w = mx.softmax(mx.random.normal((1, 4)), axis=-1, precise=True).astype(mx.float16)
    # Seven distinct materialized slices prevent repeated-input graph CSE across
    # the first call, three warmups and three measured calls. Both paths see the
    # same values and slice sequence, regardless of randomized A/B order.
    xs = mx.stack([x] * 7)
    ws = mx.stack([w] * 7)
    mx.eval(xs, ws)
    mx.synchronize()
    session = CombinePrototype(enabled=True)
    actual, expected = session(x, w), reference(x, w)
    mx.eval(actual, expected)
    mx.synchronize()
    session.read_markers_after_eval()
    atol, rtol = TOLERANCES["float16"]
    parity = dict(
        policy_pass=bool(mx.allclose(actual, expected, atol=atol, rtol=rtol).item()),
        exact=bool(mx.all(actual == expected).item()),
        max_abs_error=float(
            mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))).item()
        ),
        atol=atol,
        rtol=rtol,
    )
    before = session.dispatches
    position = dict(reference=0, native=0)

    def call(name):
        i = position[name]
        position[name] += 1
        fn = session if name == "native" else reference
        return fn(xs[i], ws[i])

    profiles = benchmark(
        {name: lambda name=name: call(name) for name in position},
        warmup=3,
        trials=3,
        seed=7,
        mx=mx,
    )
    session.read_markers_after_eval()
    assert session.dispatches - before == 7 and position == dict(reference=7, native=7)
    ratios = [
        r / n
        for r, n in zip(
            profiles["reference"]["samples_ms"], profiles["native"]["samples_ms"], strict=True
        )
    ]
    memory = {}
    del actual, expected
    mx.synchronize()
    for name, fn in [("reference", reference), ("native", session)]:
        mx.reset_peak_memory()
        baseline = mx.get_active_memory()
        result = fn(x, w)
        mx.eval(result)
        mx.synchronize()
        memory[name] = dict(
            active_before_bytes=baseline,
            peak_bytes=mx.get_peak_memory(),
            peak_extra_bytes=mx.get_peak_memory() - baseline,
            output_bytes=result.nbytes,
        )
        session.read_markers_after_eval()
        del result
    passed = parity["policy_pass"] and all(r >= 1.1 for r in ratios)
    record = dict(
        schema_version=1,
        environment=environment(mx),
        command=[
            ".venv/bin/python",
            "benchmarks/moe_port/pilot.py",
            "--output",
            str(args.output),
            "--execute-gpu",
        ],
        scope="synthetic LFM2-style K4 B1 FP16 combine, not model activations",
        model_status="MODEL BLOCKED: no local usable MoE checkpoint",
        geometry=dict(experts=[1, 4, 2048], weights=[1, 4], dtype="float16"),
        parity=parity,
        profiles=profiles,
        paired_speedups=ratios,
        operator_target_all_three_pairs=passed,
        measured_native_dispatches=session.dispatches,
        timed_native_dispatches=3,
        warmup_and_first_native_dispatches=4,
        correctness_native_dispatches=1,
        memory_probe_native_dispatches=1,
        counter_method="GPU writes one uint32 marker per unique-input kernel; "
        "read after output eval/synchronize outside timings",
        marker_bytes_per_call=4,
        memory=memory,
        memory_limitations="same-process warmed operator probe, allocator caching and "
        "marker included; not model peak or physical low-RAM qualification",
        model_decode_tokens_per_second=None,
        model_ttft_ms=None,
        model_prefill_tps=None,
        model_memory_delta_bytes=None,
        model_logits_state_tokens="NOT RUN; MODEL BLOCKED",
        reference_cached_fresh="OPEN; existing gate unchanged",
        g03="UNQUALIFIED",
        runtime_approved=False,
        production_activation="NONE",
        verdict="BLOCKED",
        operator_result="PROMISING PILOT" if passed else "REJECT PILOT",
        stop_reason="no model checkpoint; no end-to-end campaign or tuning",
        fallback_counts=dict(session.calls),
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.iterdir()
            if p.is_file()
        },
    )
    session.close()
    path = write_immutable(args.output, record)
    print(
        json.dumps(
            dict(
                evidence=str(path),
                parity=parity,
                paired_speedups=ratios,
                median_reference_ms=profiles["reference"]["median_ms"],
                median_native_ms=profiles["native"]["median_ms"],
                dispatches=record["measured_native_dispatches"],
                memory=memory,
                operator_result=record["operator_result"],
                verdict="BLOCKED",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
