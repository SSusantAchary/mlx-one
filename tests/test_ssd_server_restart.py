"""Lifecycle checks for the authenticated SSD server-restart harness."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.qualification import ssd_server_restart as harness  # noqa: E402


def result(text, ttft, matched=0, avoided=0, published=0, tier=None, completed=True):
    return harness.RequestResult(
        text, ttft, matched, avoided, published, tier, completed)


def test_parse_stream_extracts_text_metrics_and_completion():
    lines = [
        'data: {"choices":[{"delta":{"content":"Hi"}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
        '"mlx":{"matched_prefix_tokens":7,"prefix_storage_tier":"ssd"}}',
        "data: [DONE]",
    ]
    text, metrics, completed, error = harness.parse_stream(lines)
    assert text == "Hi"
    assert metrics["matched_prefix_tokens"] == 7
    assert metrics["prefix_storage_tier"] == "ssd"
    assert completed and error is None


def test_parse_stream_reports_error_and_incomplete():
    text, _, completed, error = harness.parse_stream(
        ['data: {"error":{"message":"boom"}}'])
    assert text == "" and not completed and error is not None
    _, _, completed, error = harness.parse_stream(
        ['data: {"choices":[{"delta":{"content":"Hi"}}]}'])
    assert not completed and error is None


def test_evaluate_restart_passes_on_ssd_adoption_parity_and_isolation():
    receipt = harness.evaluate_restart(
        cold=result("OUT", 900.0, published=1),
        restored=result("OUT", 120.0, matched=128, avoided=128, tier="ssd"),
        isolated=result("OTHER", 880.0),
        runtime_after={"inference": {"cold_prefix": {"hits": 1, "entries": 1}}},
    )
    assert receipt.passed
    assert receipt.output_parity and receipt.ttft_improved and receipt.client_isolated
    assert receipt.restored_storage_tier == "ssd"
    assert receipt.restored_avoided_prefill == 128
    assert receipt.isolated_avoided_prefill == 0
    assert receipt.streams_completed


def test_evaluate_restart_fails_when_cold_request_reused():
    receipt = harness.evaluate_restart(
        cold=result("OUT", 900.0, matched=64, avoided=64, published=1),
        restored=result("OUT", 120.0, matched=128, avoided=128, tier="ssd"),
        isolated=result("OTHER", 880.0),
        runtime_after={"inference": {"cold_prefix": {"hits": 1, "entries": 1}}},
    )
    assert not receipt.passed
    assert receipt.cold_matched_tokens == 64


def test_evaluate_restart_fails_without_ssd_tier():
    receipt = harness.evaluate_restart(
        cold=result("OUT", 900.0, published=1),
        restored=result("OUT", 120.0, matched=128, avoided=128, tier="ram"),
        isolated=result("OTHER", 880.0),
        runtime_after={"inference": {"cold_prefix": {"hits": 1, "entries": 1}}},
    )
    assert not receipt.passed


def test_evaluate_restart_fails_without_avoided_prefill():
    receipt = harness.evaluate_restart(
        cold=result("OUT", 900.0, published=1),
        restored=result("OUT", 120.0, matched=128, avoided=0, tier="ssd"),
        isolated=result("OTHER", 880.0),
        runtime_after={"inference": {"cold_prefix": {"hits": 1, "entries": 1}}},
    )
    assert not receipt.passed


def test_evaluate_restart_fails_when_other_client_reuses():
    receipt = harness.evaluate_restart(
        cold=result("OUT", 900.0, published=1),
        restored=result("OUT", 120.0, matched=128, avoided=128, tier="ssd"),
        isolated=result("OTHER", 100.0, matched=128, avoided=128),
        runtime_after={"inference": {"cold_prefix": {"hits": 1, "entries": 1}}},
    )
    assert not receipt.passed
    assert not receipt.client_isolated


def test_evaluate_restart_fails_on_incomplete_stream():
    receipt = harness.evaluate_restart(
        cold=result("OUT", 900.0, published=1),
        restored=result("OUT", 120.0, matched=128, avoided=128, tier="ssd",
                        completed=False),
        isolated=result("OTHER", 880.0),
        runtime_after={"inference": {"cold_prefix": {"hits": 1, "entries": 1}}},
    )
    assert not receipt.passed
    assert not receipt.streams_completed


def test_evaluate_restart_fails_without_ssd_hit():
    receipt = harness.evaluate_restart(
        cold=result("OUT", 900.0, published=1),
        restored=result("OUT", 120.0, matched=128, avoided=128, tier="ssd"),
        isolated=result("OTHER", 880.0),
        runtime_after={"inference": {"cold_prefix": {"hits": 0, "entries": 1}}},
    )
    assert not receipt.passed


def test_evaluate_restart_fails_on_output_divergence():
    receipt = harness.evaluate_restart(
        cold=result("OUT", 900.0, published=1),
        restored=result("DIFFERENT", 120.0, matched=128, avoided=128, tier="ssd"),
        isolated=result("OTHER", 880.0),
        runtime_after={"inference": {"cold_prefix": {"hits": 1, "entries": 1}}},
    )
    assert not receipt.passed
    assert not receipt.output_parity


class _FakeClient:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_run_restart_drives_two_server_lifecycles(monkeypatch):
    events = []

    class Handle:
        def stop(self):
            events.append("stop")

    def start_server():
        events.append("start")
        return Handle()

    calls = []

    def fake_request(client, *, model, api_key, prompt, max_tokens):
        calls.append((api_key, prompt))
        if prompt.startswith("warm"):
            return result("WARM", 500.0)
        if api_key == "b":
            return result("OTHER", 880.0)
        if len([c for c in calls if c[1] == "P"]) == 1:
            return result("OUT", 900.0, published=1)
        return result("OUT", 120.0, matched=128, avoided=128, tier="ssd")

    monkeypatch.setattr(harness, "request", fake_request)
    monkeypatch.setattr(
        harness, "runtime",
        lambda client, *, api_key: {"inference": {"cold_prefix": {"hits": 1, "entries": 1}}},
    )

    receipt = harness.run_restart(
        start_server=start_server,
        client_factory=lambda _: _FakeClient(),
        model="m",
        client_a_key="a",
        client_b_key="b",
        prompt="P",
        warmup_prompt="warm",
        max_tokens=8,
    )
    assert events == ["start", "stop", "start", "stop"]
    assert receipt.passed


def test_server_config_requires_budget_with_directory():
    from mlx_one.server.config import ServerConfig

    with pytest.raises(ValueError, match="SSD prefixes"):
        ServerConfig(ssd_cache_directory="/tmp/x")
    config = ServerConfig(ssd_cache_directory="/tmp/x", ssd_cache_budget_bytes=1024)
    assert config.ssd_cache_budget_bytes == 1024


def test_parse_stream_rejects_done_without_finish_event():
    text, metrics, completed, error = harness.parse_stream(
        ['data: {"choices":[{"delta":{"content":"Hi"}}]}', "data: [DONE]"])
    assert text == "Hi"
    assert metrics == {}
    assert not completed and error is None


def test_parse_stream_ignores_metrics_before_terminal_event():
    _, metrics, completed, _ = harness.parse_stream([
        'data: {"choices":[{"delta":{"content":"Hi"}}],'
        '"mlx":{"matched_prefix_tokens":9}}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
        '"mlx":{"matched_prefix_tokens":7,"avoided_prefill_tokens":7}}',
    ])
    assert completed
    assert metrics["matched_prefix_tokens"] == 7


def test_metric_rejects_missing_counter():
    with pytest.raises(RuntimeError, match="matched_prefix_tokens"):
        harness._metric({"mlx": {"avoided_prefill_tokens": 0}}, "matched_prefix_tokens")
    with pytest.raises(RuntimeError, match="avoided_prefill_tokens"):
        harness._metric({"mlx": {"matched_prefix_tokens": 0}}, "avoided_prefill_tokens")
