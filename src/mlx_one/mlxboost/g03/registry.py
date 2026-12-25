"""G03 kernel and model-scope approval; never promotes MLX-One model support."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path

from mlx_one.mlxboost.native.registry import canonical_json, digest_json, read_json, valid_profile

from .schemas import THREADGROUPS, TOLERANCES


def stable(profile):
    return valid_profile(profile) and statistics.pstdev(profile["samples_ms"]) <= (
        0.25 * statistics.mean(profile["samples_ms"])
    )


def qualified_kernel(reference, candidate):
    return (
        candidate.get("correct") is True
        and stable(reference)
        and stable(candidate.get("profile", {}))
        and reference["median_ms"] / candidate["profile"]["median_ms"] >= 1.10
    )


class G03Registry:
    def __init__(self, manifest):
        self.manifest = Path(manifest)

    def _proof(self, sha):
        if (
            not isinstance(sha, str)
            or len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)
        ):
            raise ValueError("invalid evidence digest")
        root = self.manifest.resolve().parent
        path = root / (sha + ".json")
        if path.resolve().parent != root:
            raise ValueError("evidence path escapes manifest")
        proof = read_json(path)
        if digest_json(proof) != sha:
            raise ValueError("evidence digest mismatch")
        return proof

    def match_exact(self, request, *, status):
        expected = json.loads(canonical_json(asdict(request)))
        failure = "missing_evidence"
        try:
            manifest = read_json(self.manifest)
            if (
                type(manifest.get("schema_version")) is not int
                or manifest["schema_version"] != 1
                or manifest.get("milestone") != "G03"
                or not isinstance(manifest.get("candidates"), list)
            ):
                return None, "invalid_manifest"
            matches = []
            for entry in manifest["candidates"]:
                if entry.get("request") != expected:
                    failure = "scope_mismatch"
                    continue
                if any(
                    entry.get(k) != status.get(k)
                    for k in ("implementation_sha256", "binary_sha256")
                ):
                    failure = "stale_evidence"
                    continue
                if (
                    entry.get("approved_for_runtime") is not True
                    or not isinstance(entry.get("reviewed_by"), str)
                    or not entry["reviewed_by"]
                ):
                    failure = "unapproved_evidence"
                    continue
                if entry.get("performance_status") != "qualified":
                    failure = "regression_blocked"
                    continue
                if (
                    type(entry.get("threadgroup_size")) is not int
                    or entry["threadgroup_size"] not in THREADGROUPS
                ):
                    failure = "invalid_manifest"
                    continue
                proof = self._proof(entry["evidence_sha256"])
                if (
                    type(proof.get("schema_version")) is not int
                    or proof.get("schema_version") != 1
                    or proof.get("request") != expected
                    or proof.get("milestone") != "G03"
                    or proof.get("operation") != request.operation
                    or any(
                        proof.get(k) != status.get(k)
                        for k in ("implementation_sha256", "binary_sha256")
                    )
                ):
                    failure = "stale_evidence"
                    continue
                rows = [
                    r
                    for r in proof["candidates"]
                    if r["threadgroup_size"] == entry["threadgroup_size"]
                ]
                tolerance = list(TOLERANCES[request.dtype])
                if (
                    len(rows) != 1
                    or proof.get("atol_rtol") != tolerance
                    or not qualified_kernel(proof["reference_profile"], rows[0])
                ):
                    failure = "regression_blocked"
                    continue
                if request.model_identity is not None:
                    model = self._proof(entry["model_evidence_sha256"])
                    checks = model["qualification_checks"]
                    if (
                        model.get("model_identity") != request.model_identity
                        or model.get("model_architecture") != request.model_architecture
                        or any(
                            model.get(k) != status.get(k)
                            for k in ("implementation_sha256", "binary_sha256")
                        )
                        or request.context_tokens is None
                        or request.output_tokens is None
                        or model.get("context_tokens") != request.context_tokens
                        or model.get("output_tokens") != request.output_tokens
                        or not valid_model_samples(model)
                        or not all(
                            checks.get(k) is True
                            for k in (
                                "logits",
                                "deterministic_generation",
                                "state_parity",
                                "decode_improvement_5pct",
                                "memory",
                                "repeats",
                            )
                        )
                    ):
                        failure = "model_qualification_missing_or_failed"
                        continue
                matches.append(entry)
            return (
                (min(matches, key=lambda e: e["candidate_id"]), None)
                if matches
                else (None, failure)
            )
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return None, "invalid_manifest"


def valid_model_samples(model):
    reference, custom = model.get("reference_samples"), model.get("custom_samples")
    if not isinstance(reference, list) or not isinstance(custom, list) or len(reference) < 3:
        return False
    if len(reference) != len(custom) or len(reference) > 100:
        return False
    for ref, candidate in zip(reference, custom, strict=True):
        dispatch = candidate.get("dispatch") or {}
        counts = dispatch.get("dispatch_calls", {})
        if (
            dispatch.get("counter_scope") != "materialized_encoding_after_synchronization"
            or not isinstance(counts, dict)
            or not any(type(value) is int and value > 0 for value in counts.values())
        ):
            return False
        rates = (ref.get("decode_tokens_per_second"), candidate.get("decode_tokens_per_second"))
        if (
            any(type(r) not in (int, float) or not math.isfinite(r) or r <= 0 for r in rates)
            or rates[1] < rates[0] * 1.05
            or ref.get("token_ids") != candidate.get("token_ids")
            or not ref.get("token_ids")
        ):
            return False
        peaks = (ref.get("mlx_peak_bytes"), candidate.get("mlx_peak_bytes"))
        if any(type(p) is not int or p <= 0 for p in peaks) or peaks[1] > peaks[0] + max(
            64 * 1024**2, int(peaks[0] * 0.05)
        ):
            return False
    return True
