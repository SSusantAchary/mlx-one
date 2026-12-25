"""Checksummed G03 performance evidence cannot authorize a slow or unproven path."""

import copy
import json
from dataclasses import asdict, replace

import pytest

from mlx_one.mlxboost.g03.registry import G03Registry, valid_model_samples
from mlx_one.mlxboost.native.registry import write_immutable

from .test_contracts import REQUEST, STATUS


def profile(value):
    return dict(
        status="measured",
        timing_scope="synchronized_wall",
        sample_count=3,
        median_ms=value,
        samples_ms=[value] * 3,
        methodology=dict(synchronized=True),
    )


def fixture(tmp_path, request=REQUEST):
    scope = json.loads(json.dumps(asdict(request)))
    proof = dict(
        schema_version=1,
        milestone="G03",
        operation=request.operation,
        request=scope,
        implementation_sha256=STATUS["implementation_sha256"],
        binary_sha256=STATUS["binary_sha256"],
        atol_rtol=[1e-2, 1e-2],
        reference_profile=profile(1.0),
        candidates=[dict(threadgroup_size=128, correct=True, profile=profile(0.8))],
    )
    evidence = write_immutable(tmp_path, proof)
    entry = dict(
        request=scope,
        implementation_sha256=STATUS["implementation_sha256"],
        binary_sha256=STATUS["binary_sha256"],
        threadgroup_size=128,
        candidate_id="synthetic-test-only",
        approved_for_runtime=True,
        performance_status="qualified",
        reviewed_by="synthetic fixture, no real approval",
        evidence_sha256=evidence.stem,
    )
    manifest = tmp_path / "reviewed.json"
    manifest.write_text(json.dumps(dict(schema_version=1, milestone="G03", candidates=[entry])))
    return manifest, entry, proof


def test_positive_exact_operator_fixture_and_scope_mismatch(tmp_path):
    manifest, entry, _ = fixture(tmp_path)
    candidate, reason = G03Registry(manifest).match_exact(REQUEST, status=STATUS)
    assert reason is None and candidate == entry
    assert G03Registry(manifest).match_exact(replace(REQUEST, chip="Apple M3"), status=STATUS)[
        1
    ] == ("scope_mismatch")


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"approved_for_runtime": False}, "unapproved_evidence"),
        ({"approved_for_runtime": 1}, "unapproved_evidence"),
        ({"reviewed_by": ""}, "unapproved_evidence"),
        ({"performance_status": "experimental"}, "regression_blocked"),
        ({"binary_sha256": "d" * 64}, "stale_evidence"),
        ({"evidence_sha256": "../elsewhere"}, "invalid_manifest"),
    ],
)
def test_unapproved_or_stale_never_selected(tmp_path, change, reason):
    manifest, entry, _ = fixture(tmp_path)
    entry.update(change)
    manifest.write_text(json.dumps(dict(schema_version=1, milestone="G03", candidates=[entry])))
    assert G03Registry(manifest).match_exact(REQUEST, status=STATUS)[1] == reason


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda p: p["candidates"][0].update(correct=False), "regression_blocked"),
        (lambda p: p["candidates"][0].update(profile=profile(0.95)), "regression_blocked"),
        (lambda p: p.update(atol_rtol=[1.0, 1.0]), "regression_blocked"),
        (lambda p: p.update(schema_version=True), "stale_evidence"),
    ],
)
def test_recomputed_hash_does_not_bypass_targets_or_tolerances(tmp_path, change, reason):
    manifest, entry, proof = fixture(tmp_path)
    change(proof)
    entry["evidence_sha256"] = write_immutable(tmp_path, proof).stem
    manifest.write_text(json.dumps(dict(schema_version=1, milestone="G03", candidates=[entry])))
    assert G03Registry(manifest).match_exact(REQUEST, status=STATUS)[1] == reason


def test_model_approval_requires_raw_repeats_tokens_memory_and_five_percent():
    ref = dict(decode_tokens_per_second=100.0, token_ids=[1, 2, 3], mlx_peak_bytes=100 * 1024**2)
    fast = dict(decode_tokens_per_second=110.0, token_ids=[1, 2, 3], mlx_peak_bytes=100 * 1024**2)
    fast["dispatch"] = dict(
        counter_scope="materialized_encoding_after_synchronization",
        dispatch_calls={"quantized_gemv_q4": 3},
    )
    good = dict(reference_samples=[ref] * 3, custom_samples=[fast] * 3)
    assert valid_model_samples(good)
    for mutation in (
        lambda p: p["custom_samples"][0].update(decode_tokens_per_second=104.0),
        lambda p: p["custom_samples"][0].update(token_ids=[1, 2, 4]),
        lambda p: p["custom_samples"][0].update(mlx_peak_bytes=200 * 1024**2),
        lambda p: p.update(custom_samples=[]),
        lambda p: p["custom_samples"][0]["dispatch"].update(dispatch_calls={}),
    ):
        bad = copy.deepcopy(good)
        mutation(bad)
        assert not valid_model_samples(bad)


def test_kernel_only_certificate_does_not_authorize_model(tmp_path):
    request = replace(
        REQUEST,
        model_architecture="qwen2",
        model_identity="a" * 64,
        context_tokens=128,
        output_tokens=16,
    )
    manifest, _, _ = fixture(tmp_path, request)
    assert G03Registry(manifest).match_exact(request, status=STATUS)[0] is None


def test_tolerances_are_existing_policy_values():
    from mlx_one.inference_baseline import TOLERANCES as existing
    from mlx_one.mlxboost.g03.schemas import TOLERANCES

    assert all(value == existing[dtype] for dtype, value in TOLERANCES.items())
