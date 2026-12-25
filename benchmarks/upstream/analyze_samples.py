"""Derive research CSV tables from immutable result capsules, without promotion."""

import csv
import json
import math
import statistics
from pathlib import Path


def capsule(root, name):
    files = list((root / name).glob("*.json"))
    if len(files) != 1:
        raise ValueError("expected one complete capsule: " + name)
    return json.loads(files[0].read_text()), str(files[0].relative_to(root))


def percentile(values, q):
    ordered = sorted(values)
    i = (len(ordered) - 1) * q
    lo = int(i)
    hi = math.ceil(i)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (i - lo)


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    output = args.run / "measurements"
    output.mkdir(exist_ok=True)
    rows, raw = [], []
    counts = dict(g03=0, omlx=0, mtplx=0, G01=0, G02=0)
    for name in ("verify-rows", "affine-qwen25-q8", "affine-llama-q4"):
        data, evidence = capsule(args.run, name)
        for case in data["cases"]:
            counts["mtplx"] += case["mtplx_materialized_dispatches"]
            for candidate, result in case["candidates"].items():
                if "profile" not in result:
                    continue
                profile = result["profile"]
                batch = case.get("calls_per_timing_window", 1)
                correct = (
                    result["correct"]
                    if "correct" in result
                    else result["first"]["correct"] and result["last"]["correct"]
                )
                count = result.get("materialized_dispatches")
                if candidate == "g03_current":
                    counts["g03"] += count
                if candidate.startswith("omlx"):
                    counts["omlx"] += count
                item = dict(
                    experiment=name,
                    role=case.get("role", "synthetic"),
                    bits=case["bits"],
                    dtype=case["dtype"],
                    group=case["group"],
                    M=case["M"],
                    K=case["K"],
                    N=case["N"],
                    calls_per_window=batch,
                    candidate=candidate,
                    correct=correct,
                    median_us=profile["median_ms"] * 1000 / batch,
                    p10_us=percentile(profile["samples_ms"], 0.1) * 1000 / batch,
                    p90_us=profile["p90_ms"] * 1000 / batch,
                    stdev_us=profile["stdev_ms"] * 1000 / batch,
                    speedup=profile["speedup"],
                    materialized_dispatches=count,
                    graph_construction_us=result.get("graph_construction_only", {}).get(
                        "median_ms", 0
                    )
                    * 1000
                    / batch,
                    evidence=evidence,
                )
                rows.append(item)
                for index, value in enumerate(profile["samples_ms"]):
                    raw.append(
                        dict(
                            experiment=name,
                            case=f"q{case['bits']}-{case['dtype']}-g{case['group']}-{case['M']}x{case['K']}x{case['N']}-b{batch}",
                            candidate=candidate,
                            trial=index + 1,
                            window_ms=value,
                        )
                    )
    write(output / "quantized-summary.csv", rows)
    write(output / "quantized-raw-samples.csv", raw)
    validated = []
    for label in ("qwen25-q8", "llama-q4"):
        data, evidence = capsule(args.run, "verifier-validation-" + label)
        for case in data["cases"]:
            counts["mtplx"] += case["materialized_native_dispatches"]
            for row in case["repeats"]:
                validated.append(
                    dict(
                        model=label,
                        M=case["M"],
                        K=case["K"],
                        N=case["N"],
                        repeat=row["repeat"],
                        correct=case["output_parity"]["correct"],
                        max_abs_error=case["output_parity"]["max_abs_error"],
                        reference_us=row["profiles"]["mlx_reference"]["median_ms"] * 1000,
                        mtplx_us=row["profiles"]["mtplx"]["median_ms"] * 1000,
                        speedup=row["speedup"],
                        stable=row["stable"],
                        all_five_kernel_targets=case["promotion_target_each_repeat"],
                        evidence=evidence,
                    )
                )
    write(output / "verifier-real-activation-repeats.csv", validated)
    data, evidence = capsule(args.run, "fused-patterns")
    fused = []
    for case in data["cases"]:
        counts[case["operation"]] += case["native_dispatches"]
        for name, profile in case["profiles"].items():
            fused.append(
                dict(
                    operation=case["operation"],
                    M=case["M"],
                    width=case["width"],
                    dtype=case["dtype"],
                    candidate=name,
                    correct=case.get("norm", case.get("output"))["correct"],
                    residual_exact=case.get("summed", {}).get("exact"),
                    median_us=profile["median_ms"] * 1000,
                    p10_us=percentile(profile["samples_ms"], 0.1) * 1000,
                    p90_us=profile["p90_ms"] * 1000,
                    stdev_us=profile["stdev_ms"] * 1000,
                    speedup_over_compiled=case["profiles"]["compiled"]["median_ms"]
                    / profile["median_ms"],
                    evidence=evidence,
                )
            )
    write(output / "fused-summary.csv", fused)
    sustained = []
    for label in ("qwen25-q8", "llama-q4"):
        data, evidence = capsule(args.run, "sustained-" + label)
        for case in data["cases"]:
            if case["status"] != "MEASURED":
                continue
            for name, samples in case["samples"].items():
                for index, row in enumerate(samples):
                    number = sum((row["dispatch"] or {}).get("dispatch_calls", {}).values())
                    counts["g03"] += number
                    sustained.append(
                        dict(
                            model=label,
                            context=case["context"],
                            backend=name,
                            repeat=index + 1,
                            generated_tokens=row["generated_tokens"],
                            decode_tps=row["decode_tokens_per_second"],
                            prefill_tps=row["prefill_tps"],
                            ttft_ms=row["time_to_first_token_ms"],
                            peak_mlx_bytes=row["peak_mlx_bytes"],
                            native_g03_dispatches=number,
                            token_ids_equal=case["comparisons"][index]["token_ids_equal"],
                            decode_ratio=case["comparisons"][index]["decode_ratio"],
                            evidence=evidence,
                        )
                    )
    write(output / "sustained-model-samples.csv", sustained)
    cache, evidence = capsule(args.run, "cache-prefix")
    lookups = []
    for case in cache["index_only"]:
        for name, values in case["samples_ms"].items():
            lookups.append(
                dict(
                    entries=case["entries"],
                    tokens=case["tokens"],
                    candidate=name,
                    median_ms=statistics.median(values),
                    p10_ms=percentile(values, 0.1),
                    p90_ms=percentile(values, 0.9),
                    python_heap_bytes=case["traced_python_heap_bytes"][name],
                    evidence=evidence,
                )
            )
    write(output / "prefix-index-summary.csv", lookups)
    requests = []
    for case in cache["runtime"]:
        for name, samples in case["samples"].items():
            for index, row in enumerate(samples):
                requests.append(
                    dict(
                        context=case["context"],
                        backend=name,
                        repeat=index + 1,
                        ttft_ms=row["time_to_first_token_ms"],
                        decode_tps=row["decode_tokens_per_second"],
                        executed_prefill_tokens=row["executed_prefill_tokens"],
                        peak_mlx_bytes=row["peak_mlx_bytes"],
                        token_ids_equal=case["tokens_equal"],
                        evidence=evidence,
                    )
                )
    write(output / "existing-prefix-runtime.csv", requests)
    kv = []
    for tokens in (128, 4096):
        for bits in (16, 8, 4):
            case, evidence = capsule(args.run, f"kv-memory-{tokens}-{bits}")
            kv.append(
                dict(
                    tokens=tokens,
                    bits=bits,
                    encoded_logical_bytes=case["encoded_logical_bytes"],
                    encoded_allocated_bytes=case["encoded_allocated_bytes"],
                    returned_dense_bytes=case["returned_dense_bytes"],
                    fresh_process_peak_extra_bytes=case["peak_extra_bytes"],
                    key_policy_pass=case["key_error"]["correct"],
                    value_policy_pass=case["value_error"]["correct"],
                    append_clone_materialize_us=case["append_clone_materialize"]["median_ms"]
                    * 1000,
                    evidence=evidence,
                )
            )
    write(output / "kv-storage-summary.csv", kv)
    summary = dict(
        schema_version=1,
        run_id=args.run.name,
        phase0="PRESERVED",
        g03="UNQUALIFIED",
        production_activation="NONE",
        custom_dispatches=counts,
        total_custom_dispatches=sum(counts.values()),
        quantized_profile_rows=len(rows),
        quantized_timing_samples=len(raw),
        verified_verifier_geometries=[
            dict(model=label, M=m)
            for label, m in [("qwen25-q8", 6), ("llama-q4", 4), ("llama-q4", 6)]
        ],
        model_qualification=False,
        reference_parity="OPEN — deterministic shape-dependent arithmetic localized; no fix",
        artifacts={p.name: str(p.relative_to(args.run)) for p in output.glob("*.csv")},
    )
    (args.run / "measured-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
