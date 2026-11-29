#!/usr/bin/env python3
"""Held-out long-context quality harness for Gate D (Q8 first, then Q4).

Builds a checksummed, provenance-backed held-out dataset (documents plus
retrieval needles across every depth band), then routes each quantized profile
through the existing ``inference_baseline_worker`` quality workload. That worker
supplies the isolation evidence ``evaluate_quality`` requires and writes the
checksummed ``evidence-quantized_paged_kv.json`` artifact Gate D consumes.

The dataset builder, profile builder, and receipt assembly are pure and unit
tested; the model-backed run is exercised by the checkpoint qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from mlx_one.quality_dataset import DEPTH_BANDS, QUALITY_SCHEMA, SCORER_VERSION

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_LIMITS = {
    "max_logit_error": 0.75,
    "max_mean_nll_delta": 0.05,
    "max_retrieval_accuracy_drop": 0.02,
}

REQUIRED_ARTIFACTS = (
    "manifest.json",
    "quality.json",
    "parity.json",
    "retrieval.json",
    "held-out-quality.json",
    "quantized-attention-correctness.json",
    "evidence-quantized_paged_kv.json",
)

_FILLER = (
    "The regional service records each observation with a stable identifier and a "
    "bounded retention window. Operators review the queue depth, the admission "
    "policy, and the cache invalidation schedule before promoting a change. "
    "Measurements are sampled, labelled, and archived so later audits can replay "
    "the exact traffic that produced each decision. "
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pad_to_tokens(tokenizer: Any, text: str, target: int) -> str:
    while len(tokenizer.encode(text)) < target:
        text += _FILLER
    return text


def _needle(index: int) -> str:
    return f"ZEBRA-{index:05d}"


def build_quality_dataset(
    directory: Path,
    *,
    tokenizer: Any,
    context_tokens: int,
    documents: int = 100,
    per_band: int = 20,
    seed: int = 17,
) -> dict[str, Any]:
    """Write documents.jsonl, retrieval.jsonl and a checksummed manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    document_rows = []
    for index in range(documents):
        body = _pad_to_tokens(tokenizer, f"Document {index}. ", max(context_tokens + 512, 2048))
        document_rows.append({"id": f"doc-{index:04d}", "text": body})
    retrieval_rows = []
    for band_index, band in enumerate(DEPTH_BANDS):
        for offset in range(per_band):
            index = band_index * per_band + offset
            code = _needle(index)
            depth = (band_index + 0.5) / len(DEPTH_BANDS)
            filler = _pad_to_tokens(tokenizer, "", context_tokens)
            cut = int(len(filler) * depth)
            context = f"{filler[:cut]} The access code is {code}. {filler[cut:]}"
            context = _pad_to_tokens(tokenizer, context, context_tokens)
            retrieval_rows.append({
                "id": f"ret-{index:04d}",
                "context_tokens": context_tokens,
                "depth_band": band,
                "context": context,
                "question": "What is the access code? Answer with the code only.",
                "accepted_answers": [
                    code,
                    f"The access code is {code}.",
                    f"The access code is {code}",
                ],
            })
    rng.shuffle(retrieval_rows)
    documents_path = directory / "documents.jsonl"
    retrieval_path = directory / "retrieval.jsonl"
    documents_path.write_text("".join(json.dumps(r) + "\n" for r in document_rows))
    retrieval_path.write_text("".join(json.dumps(r) + "\n" for r in retrieval_rows))
    manifest = {
        "schema_version": QUALITY_SCHEMA,
        "split": "held_out",
        "dataset_id": f"synthetic-held-out-{context_tokens}-{seed}",
        "provenance": "deterministic synthetic generator; no external data",
        "license": "internal-synthetic",
        "settings": {
            "scorer": SCORER_VERSION,
            "min_oracle_retrieval_accuracy": 0.9,
            "context_lengths": [context_tokens],
        },
        "documents": {"path": documents_path.name, "sha256": _sha256(documents_path)},
        "retrieval": {"path": retrieval_path.name, "sha256": _sha256(retrieval_path)},
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return {"manifest": manifest_path, "manifest_sha256": _sha256(manifest_path),
            "documents": len(document_rows), "retrieval": len(retrieval_rows)}


def quality_profile(
    *,
    model: str,
    revision: str,
    manifest: Path,
    dataset_identity: dict[str, Any],
    context_tokens: int,
    kv_bits: int,
    limits: dict[str, float],
    output_tokens: int = 64,
    chunk_tokens: int = 512,
    page_tokens: int = 32,
    slots: int = 1,
    timeout_seconds: float = 600,
    seed: int = 17,
):
    """Build the worker profile that runs the held-out quality workload."""
    from mlx_one.inference_baseline import BaselineProfile

    return BaselineProfile(
        model_id=model,
        revision=revision,
        inference_mode="paged",
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        slots=slots,
        timeout_seconds=timeout_seconds,
        cache_type=f"q{kv_bits}_0",
        kv_bits=kv_bits,
        page_tokens=page_tokens,
        chunk_tokens=chunk_tokens,
        execution_dtype="float16",
        quality_manifest=str(manifest),
        quality_dataset_identity=dataset_identity,
        quality_limits=limits,
        seed=seed,
        workload="quality",
    )


def assemble_receipt(output: Path, outcome: dict[str, Any]) -> dict[str, Any]:
    """Read the worker's quality, parity, evidence, and integrity artifacts.

    Abnormal worker exits (``timeout``, ``worker_failed``, rejected profiles)
    are preserved as structured receipts with ``passed: false`` instead of
    raising on the artifacts they never produced. A completed run must carry
    every checksummed artifact the Gate D consumer reads.
    """
    from mlx_one.inference_qualification import validate_integrity

    status = outcome.get("status")

    def read(name: str) -> dict[str, Any] | None:
        path = output / name
        return json.loads(path.read_text()) if path.is_file() else None

    if status != "completed":
        quality = read("quality.json")
        return {
            "status": status,
            "quality": quality,
            "metrics": (quality or {}).get("metrics"),
            "coverage": None,
            "quality_kind": None,
            "evidence": None,
            "artifacts": {},
            "integrity_verified": False,
            "failure": outcome,
            "passed": False,
        }
    missing = [name for name in REQUIRED_ARTIFACTS if not (output / name).is_file()]
    if not (output / "result-integrity.json").is_file():
        missing.append("result-integrity.json")
    if missing:
        raise ValueError(f"required artifacts missing: {', '.join(missing)}")
    integrity = validate_integrity(output, required=REQUIRED_ARTIFACTS)
    quality = read("quality.json")
    parity = read("parity.json")
    evidence = read("evidence-quantized_paged_kv.json")
    artifacts = {name: integrity[name] for name in REQUIRED_ARTIFACTS}
    return {
        "status": status,
        "quality": quality,
        "metrics": (quality or {}).get("metrics"),
        "coverage": (parity or {}).get("coverage"),
        "quality_kind": (parity or {}).get("quality_kind"),
        "evidence": evidence,
        "artifacts": artifacts,
        "integrity_verified": True,
        "passed": (quality or {}).get("status") == "passed",
    }


def run_quality(profile, output: Path) -> dict[str, Any]:
    """Run the profile through the existing worker and assemble the receipt."""
    from mlx_one.hardware import detect_hardware
    from mlx_one.inference_baseline import run_profile, source_provenance

    outcome = run_profile(
        profile, output, hardware=detect_hardware().to_dict(),
        provenance=source_provenance(ROOT))
    return assemble_receipt(output, outcome)


def oracle_preflight(
    bundle: Any,
    *,
    manifest: Path,
    context_tokens: int,
    output_tokens: int = 64,
    chunk_tokens: int = 512,
    page_tokens: int = 32,
    seed: int = 17,
) -> dict[str, Any]:
    """Run only the FP16 oracle retrieval so fixtures can be validated cheaply."""
    from mlx_one import BatchingConfig, CacheConfig, Engine, MemoryPressureConfig
    from mlx_one.quality_dataset import load_quality_manifest, retrieval_score

    dataset = load_quality_manifest(manifest)
    fixtures = []
    for row in sorted(dataset["retrieval"], key=lambda r: r["id"]):
        if row["context_tokens"] != context_tokens:
            continue
        prompt = row["context"] + "\n" + row["question"]
        with Engine(
            bundle, inference_mode="reference_dense",
            execution_dtype="float16",
            cache_config=CacheConfig(backend="dense", prefix_cache_enabled=False,
                                     key_type="f16", value_type="f16",
                                     block_size_tokens=page_tokens),
            batching_config=BatchingConfig(prefill_chunk_size=chunk_tokens),
            memory_pressure_config=MemoryPressureConfig(enabled=False),
        ) as engine:
            engine._cache_manager.harness_only = True
            answer = engine.generate(prompt, max_tokens=output_tokens,
                                     temperature=0, seed=seed).text
        fixtures.append({
            "id": row["id"], "depth_band": row["depth_band"],
            "expected": row["accepted_answers"][0],
            "answer": answer,
            "retrieved": retrieval_score(answer, row["accepted_answers"]),
        })
    accuracy = sum(f["retrieved"] for f in fixtures) / max(len(fixtures), 1)
    return {"oracle_accuracy": accuracy, "cases": len(fixtures), "fixtures": fixtures}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--revision", default="060db6499f32faf8b98477b0a26969ef7d8b9987")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--documents", type=int, default=100)
    parser.add_argument("--per-band", type=int, default=20)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--bits", type=int, nargs="+", default=[8, 4])
    parser.add_argument("--preflight", action="store_true",
                        help="Run only the FP16 oracle retrieval and exit.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from mlx_one.quality_dataset import load_quality_manifest
    from mlx_one.text.loading import _load_tokenizer, _resolve, resolve_text_model_type

    root = _resolve(args.model, revision=args.revision, offline=True, cache_dir=None)
    tokenizer = _load_tokenizer(root, resolve_text_model_type(root, offline=True))
    built = build_quality_dataset(
        args.dataset_dir, tokenizer=tokenizer, context_tokens=args.context,
        documents=args.documents, per_band=args.per_band)
    dataset = load_quality_manifest(built["manifest"])
    if args.preflight:
        from mlx_one.text import load_text_model

        bundle = load_text_model(args.model, revision=args.revision, offline=True)
        preflight = oracle_preflight(
            bundle, manifest=built["manifest"], context_tokens=args.context,
            output_tokens=args.output_tokens)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "oracle-preflight.json").write_text(
            json.dumps(preflight, indent=2, sort_keys=True))
        print(json.dumps(preflight, indent=2, sort_keys=True))
        return
    receipts = []
    for bits in args.bits:
        profile = quality_profile(
            model=args.model, revision=args.revision, manifest=built["manifest"],
            dataset_identity=dataset["identity"], context_tokens=args.context,
            kv_bits=bits, limits=DEFAULT_LIMITS, output_tokens=args.output_tokens,
            slots=args.slots, timeout_seconds=args.timeout_seconds)
        receipts.append(run_quality(profile, args.output / f"q{bits}_0"))
    payload = {"dataset": {k: str(v) for k, v in built.items()}, "receipts": receipts}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "gate-d-quality.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
