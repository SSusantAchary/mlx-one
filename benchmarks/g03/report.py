"""Derive transparent CSV/JSON tables from completed immutable campaign records."""

import argparse
import csv
import hashlib
import json
import random
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def native_count(row):
    return sum((row.get("dispatch") or {}).get("dispatch_calls", {}).values())


def interval(reference, candidate):
    """Paired-round percentile bootstrap of median latency ratio, seed 7."""
    if len(reference) != len(candidate):
        raise ValueError("unpaired profile samples")
    rng = random.Random(7)
    ratios = []
    for _ in range(1000):
        indices = rng.choices(range(len(reference)), k=len(reference))
        ratios.append(
            statistics.median(reference[i] for i in indices)
            / statistics.median(candidate[i] for i in indices)
        )
    ratios.sort()
    return [ratios[24], ratios[974]]


def write_csv(path, rows):
    if not rows:
        raise ValueError("missing measured rows: " + str(path))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    final = root / "final"
    kernels, model_rows, cold_rows, scopes, skipped = [], [], [], [], []
    paths = list((final / "kernel-matrix").glob("*.json"))
    paths += list((final / "models").glob("*/kernels/*.json"))
    for path in paths:
        record = read(path)
        if "reference_profile" not in record:
            continue
        request = record["request"]
        reference = record["reference_profile"]
        for candidate in record["candidates"]:
            profile = candidate.get("profile")
            if profile is None:
                continue
            low, high = interval(reference["samples_ms"], profile["samples_ms"])
            kernels.append(
                dict(
                    scope="model" if "representative_layer" in record else "synthetic",
                    model_identity=record.get("model_identity", ""),
                    bits=request["bits"],
                    dtype=request["dtype"],
                    group=request["group_size"],
                    K=request["shape"][-1],
                    N=request["weight_shape"][0],
                    threads=candidate["threadgroup_size"],
                    reference_us=reference["median_ms"] * 1000,
                    native_us=profile["median_ms"] * 1000,
                    speedup=candidate["speedup"],
                    ratio_bootstrap_95_low=low,
                    ratio_bootstrap_95_high=high,
                    native_stdev_us=profile["stdev_ms"] * 1000,
                    native_p90_us=profile["p90_ms"] * 1000,
                    materialized_dispatches=candidate["materialized_gpu_dispatches"],
                    correct=candidate["correct"],
                    kernel_target=candidate["kernel_target_passed"],
                    max_abs_error=candidate["max_abs_error"],
                    evidence=str(path.relative_to(root)),
                )
            )

    models = []
    for label in ("qwen25-q8", "qwen3-q8", "llama-q4", "qwen25-15-q4"):
        files = list((final / "models" / label).glob("*.json"))
        if len(files) != 1:
            raise ValueError("missing completed model: " + label)
        record = read(files[0])
        models.append(record)
        for case in record["cases"]:
            if case["status"] != "measured":
                skipped.append(dict(model=label, **case))
                continue
            scopes.append(
                dict(
                    model=label,
                    context=case["context"],
                    qualification_checks=case["qualification_checks"],
                    reference_fresh=case["parity"]["reference_fresh_gate"],
                    filtered_logits=case["parity"]["logits_passed"],
                    unfiltered_logits=case["unfiltered_parity"]["logits_passed"],
                    unfiltered_state=case["unfiltered_parity"]["state_passed"],
                    unfiltered_generation=case["unfiltered_generation_agreement"],
                    selected_geometries=len(record["kernel_plan"]["choices"]),
                    verdict="NOT QUALIFIED — correctness and performance",
                    evidence=str(files[0].relative_to(root)),
                )
            )
            for backend, samples in case["samples"].items():
                for i, sample in enumerate(samples):
                    ref = case["samples"]["mlx_reference"][i]
                    model_rows.append(
                        dict(
                            model=label,
                            revision=record["revision"],
                            context=case["context"],
                            backend=backend,
                            repeat=i + 1,
                            decode_tps=sample["decode_tokens_per_second"],
                            decode_ratio=sample["decode_tokens_per_second"]
                            / ref["decode_tokens_per_second"],
                            prefill_tps=sample["prefill_tokens_per_second"],
                            ttft_ms=sample["time_to_first_token_ms"],
                            wall_ms=sample["wall_ms"],
                            adapter_setup_ms=sample["adapter_setup_ms"],
                            peak_mlx_bytes=sample["mlx_peak_bytes"],
                            process_high_water_rss_bytes=sample["process_peak_rss_bytes"],
                            materialized_native_dispatches=native_count(sample),
                            native_layers=(sample.get("dispatch") or {}).get("native_layers", 0),
                            actual_output_tokens=sample["actual_output_tokens"],
                            token_ids_equal_reference=sample["token_ids"] == ref["token_ids"],
                            token_ids_sha256=hashlib.sha256(
                                json.dumps(sample["token_ids"]).encode()
                            ).hexdigest(),
                            input_ids_sha256=case["input_ids_sha256"],
                            evidence=str(files[0].relative_to(root)),
                        )
                    )
        for path in (final / "cold" / label).glob("*/*.json"):
            cold = read(path)
            row = cold["first_request"]
            cold_rows.append(
                dict(
                    model=label,
                    backend=row["backend"],
                    context=cold["context"],
                    initialization_ms=cold["initialization_ms"],
                    load_ms=cold["model_load_ms"],
                    ttft_ms=row["time_to_first_token_ms"],
                    decode_tps=row["decode_tokens_per_second"],
                    peak_mlx_bytes=row["mlx_peak_bytes"],
                    materialized_native_dispatches=native_count(row),
                    evidence=str(path.relative_to(root)),
                )
            )
    write_csv(root / "kernel-measurements.csv", kernels)
    write_csv(root / "model-measurements.csv", model_rows)
    write_csv(root / "cold-measurements.csv", cold_rows)

    # Historical one-row prototype is a separate non-paired run. Its binary was
    # not preserved; never mislabel this as a rerun or a causal SIMD comparison.
    repo = Path(__file__).resolve().parents[2]
    historical = []
    latest = models[0]
    for path in (repo / "local/mlxboost-g03/campaign-pilot-qwen25-q8/kernels").glob("*.json"):
        old = read(path)
        candidates = [c for c in old["candidates"] if "speedup" in c]
        best = max(candidates, key=lambda c: c["speedup"])
        matched = [
            row
            for row in kernels
            if row["model_identity"] == latest["model_identity"]
            and row["K"] == old["request"]["shape"][-1]
            and row["N"] == old["request"]["weight_shape"][0]
            and row["group"] == old["request"]["group_size"]
            and row["dtype"] == old["request"]["dtype"]
        ]
        historical.append(
            dict(
                K=old["request"]["shape"][-1],
                N=old["request"]["weight_shape"][0],
                initial_best_speedup=best["speedup"],
                optimized_best_speedup=max(r["speedup"] for r in matched),
                initial_source=old["implementation_sha256"],
                initial_binary=old["binary_sha256"],
                old_evidence=str(path.relative_to(repo)),
                comparison="historical, non-paired; original binary unavailable",
            )
        )
    write_csv(root / "historical-variant-comparison.csv", historical)
    measured = dict(
        schema_version=1,
        milestone="G03",
        verdict="UNQUALIFIED",
        runtime_approved=False,
        default_off=True,
        model_scopes=scopes,
        skipped_contexts=skipped,
        kernel_candidate_rows=len(kernels),
        synthetic_geometries=sum(
            1 for p in paths if "kernel-matrix" in p.parts and "reference_profile" in read(p)
        ),
        kernel_targets_met=sum(r["kernel_target"] for r in kernels),
        model_sample_rows=len(model_rows),
        cold_processes=len(cold_rows),
        methodology="synchronized wall, randomized/interleaved A/B, five model repeats; "
        "bootstrap descriptive only, no target rule changed",
        limitations=[
            "M4 32 GiB only; no physical 8/16/24 GiB results",
            "OS caches, thermals and clocks uncontrolled",
            "MLX allocation counters and process high-water RSS; physical footprint not measured",
            "Historical initial variant comparison is not paired and was not rerun",
            "16 generated tokens, EOS respected; not a long-generation qualification",
        ],
        artifacts=dict(
            kernels="kernel-measurements.csv",
            models="model-measurements.csv",
            cold="cold-measurements.csv",
            historical="historical-variant-comparison.csv",
        ),
    )
    (root / "measured-summary.json").write_text(json.dumps(measured, indent=2) + "\n")
    print(
        len(kernels),
        "kernel rows;",
        len(model_rows),
        "model rows;",
        len(cold_rows),
        "cold processes",
    )


if __name__ == "__main__":
    main()
