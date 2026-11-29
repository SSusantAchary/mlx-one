"""Checks for the held-out Gate D quality harness."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.qualification import gate_d_quality as harness  # noqa: E402


class _WordTokenizer:
    def encode(self, text):
        return text.split()


def test_build_dataset_is_checksummed_and_loadable(tmp_path):
    built = harness.build_quality_dataset(
        tmp_path, tokenizer=_WordTokenizer(), context_tokens=64,
        documents=4, per_band=2)
    from mlx_one.quality_dataset import load_quality_manifest

    dataset = load_quality_manifest(built["manifest"])
    assert len(dataset["documents"]) == 4
    assert len(dataset["retrieval"]) == 10
    assert dataset["identity"]["schema_version"] == "native-held-out-quality-v1"


def test_build_dataset_covers_every_depth_band(tmp_path):
    harness.build_quality_dataset(
        tmp_path, tokenizer=_WordTokenizer(), context_tokens=64,
        documents=2, per_band=3)
    rows = [json.loads(line) for line in
            (tmp_path / "retrieval.jsonl").read_text().splitlines()]
    bands = {row["depth_band"] for row in rows}
    assert bands == {"start", "quarter", "middle", "three_quarter", "end"}
    assert all(row["accepted_answers"] for row in rows)


def test_tampered_dataset_fails_checksum(tmp_path):
    built = harness.build_quality_dataset(
        tmp_path, tokenizer=_WordTokenizer(), context_tokens=64,
        documents=2, per_band=1)
    (tmp_path / "documents.jsonl").write_text("tampered\n")
    from mlx_one.quality_dataset import load_quality_manifest

    with pytest.raises(ValueError, match="checksum"):
        load_quality_manifest(built["manifest"])


def test_quality_profile_routes_through_quality_workload(tmp_path):
    built = harness.build_quality_dataset(
        tmp_path, tokenizer=_WordTokenizer(), context_tokens=64,
        documents=2, per_band=1)
    from mlx_one.quality_dataset import load_quality_manifest

    dataset = load_quality_manifest(built["manifest"])
    profile = harness.quality_profile(
        model="Qwen/Qwen2.5-0.5B",
        revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
        manifest=built["manifest"], dataset_identity=dataset["identity"],
        context_tokens=64, kv_bits=8, limits=harness.DEFAULT_LIMITS)
    assert profile.workload == "quality"
    assert profile.kv_bits == 8
    assert profile.cache_type == "q8_0"
    assert profile.inference_mode == "paged"
    assert profile.execution_dtype == "float16"
    assert profile.slots == 1
    assert profile.timeout_seconds == 600
    assert profile.quality_manifest == str(built["manifest"])


def test_real_evaluator_passes_with_isolation_evidence():
    from mlx_one.inference_qualification import evaluate_quality

    parity = {
        "max_error": 0.1,
        "held_out_nll_mean_delta": 0.01,
        "quality_kind": "native-held-out-quality-v1",
        "coverage": {"eligible": True},
        "prefix_isolation_passed": True,
        "seeded_rng_isolation": True,
        "cancelled_request_isolated": True,
    }
    retrieval = {"oracle_accuracy": 1.0, "target_accuracy": 0.99,
                 "min_oracle_accuracy": 0.9}
    result = evaluate_quality(parity, retrieval, harness.DEFAULT_LIMITS)
    assert result["status"] == "passed", result


def test_real_evaluator_requires_quality_kind():
    from mlx_one.inference_qualification import evaluate_quality

    parity = {"max_error": 0.1, "held_out_nll_mean_delta": 0.01,
              "coverage": {"eligible": True}}
    retrieval = {"oracle_accuracy": 1.0, "target_accuracy": 1.0,
                 "min_oracle_accuracy": 0.9}
    result = evaluate_quality(parity, retrieval, harness.DEFAULT_LIMITS)
    assert result["status"] == "diagnostic"


def _write_worker_outputs(output: Path, *, quality_status: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps({
        "schema_version": "native-baseline-v1",
        "profile": {"workload": "quality"},
    }))
    (output / "quality.json").write_text(json.dumps({
        "status": quality_status,
        "metrics": {"max_logit_error": 0.1, "mean_nll_delta": 0.01,
                    "retrieval_accuracy_drop": 0.01},
    }))
    (output / "parity.json").write_text(json.dumps({
        "quality_kind": "native-held-out-quality-v1",
        "coverage": {"eligible": True},
    }))
    (output / "retrieval.json").write_text(json.dumps({"fixtures": []}))
    (output / "held-out-quality.json").write_text(json.dumps({"document_count": 100}))
    (output / "quantized-attention-correctness.json").write_text(
        json.dumps({"within_tolerance": True}))
    (output / "evidence-quantized_paged_kv.json").write_text(json.dumps({
        "feature": "quantized_paged_kv", "status": quality_status,
    }))
    integrity = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in harness.REQUIRED_ARTIFACTS
    }
    (output / "result-integrity.json").write_text(json.dumps(integrity))


def test_assemble_receipt_reads_worker_artifacts(tmp_path):
    _write_worker_outputs(tmp_path, quality_status="passed")
    receipt = harness.assemble_receipt(tmp_path, {"status": "completed"})
    assert receipt["passed"]
    assert receipt["integrity_verified"]
    assert receipt["quality_kind"] == "native-held-out-quality-v1"
    assert receipt["evidence"]["feature"] == "quantized_paged_kv"
    assert set(receipt["artifacts"]) == set(harness.REQUIRED_ARTIFACTS)


def test_assemble_receipt_rejects_missing_artifact(tmp_path):
    _write_worker_outputs(tmp_path, quality_status="passed")
    (tmp_path / "retrieval.json").unlink()
    with pytest.raises(ValueError, match="missing"):
        harness.assemble_receipt(tmp_path, {"status": "completed"})


def test_assemble_receipt_rejects_failed_quality(tmp_path):
    _write_worker_outputs(tmp_path, quality_status="failed")
    receipt = harness.assemble_receipt(tmp_path, {"status": "completed"})
    assert not receipt["passed"]


def test_assemble_receipt_preserves_timeout_as_structured_failure(tmp_path):
    receipt = harness.assemble_receipt(
        tmp_path, {"status": "timeout", "exit_code": -15})
    assert receipt["status"] == "timeout"
    assert receipt["passed"] is False
    assert receipt["integrity_verified"] is False
    assert receipt["failure"]["exit_code"] == -15


def test_assemble_receipt_preserves_worker_failed_as_structured_failure(tmp_path):
    receipt = harness.assemble_receipt(
        tmp_path, {"status": "worker_failed", "exit_code": 1})
    assert receipt["status"] == "worker_failed"
    assert receipt["passed"] is False
    assert receipt["failure"]["exit_code"] == 1


def test_assemble_receipt_requires_manifest_on_completion(tmp_path):
    _write_worker_outputs(tmp_path, quality_status="passed")
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(ValueError, match="manifest.json"):
        harness.assemble_receipt(tmp_path, {"status": "completed"})


def test_assemble_receipt_requires_integrity_on_completion(tmp_path):
    _write_worker_outputs(tmp_path, quality_status="passed")
    (tmp_path / "result-integrity.json").unlink()
    with pytest.raises(ValueError, match="result-integrity.json"):
        harness.assemble_receipt(tmp_path, {"status": "completed"})


def test_assemble_receipt_rejects_tampered_artifact(tmp_path):
    _write_worker_outputs(tmp_path, quality_status="passed")
    (tmp_path / "quality.json").write_text(json.dumps({"status": "passed", "tampered": True}))
    with pytest.raises(ValueError, match="stale"):
        harness.assemble_receipt(tmp_path, {"status": "completed"})


def test_assemble_receipt_reads_exact_quantized_kv_evidence(tmp_path):
    _write_worker_outputs(tmp_path, quality_status="passed")
    (tmp_path / "evidence-long_context.json").write_text(json.dumps({
        "feature": "long_context", "status": "passed",
    }))
    integrity = json.loads((tmp_path / "result-integrity.json").read_text())
    integrity["evidence-long_context.json"] = hashlib.sha256(
        (tmp_path / "evidence-long_context.json").read_bytes()).hexdigest()
    (tmp_path / "result-integrity.json").write_text(json.dumps(integrity))
    receipt = harness.assemble_receipt(tmp_path, {"status": "completed"})
    assert receipt["evidence"]["feature"] == "quantized_paged_kv"
