"""Short lifecycle checks for the HTTP continuous-batching harness."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import cache_runtime_bench as harness  # noqa: E402


def spec(workload, *, concurrency=4):
    return harness.RunSpec("model", 2048, 4, workload, 0, concurrency, 25.0, 100.0)


class _FakeResponse:
    def __init__(self, lines, delay):
        self.status_code = 200
        self._lines = lines
        self._delay = delay

    async def aiter_lines(self):
        for line in self._lines:
            await asyncio.sleep(self._delay)
            yield line


class _FakeStream:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *exc):
        return False


class _FakeClient:
    def __init__(self, lines, delay=0.0):
        self._lines = lines
        self._delay = delay

    def stream(self, *args, **kwargs):
        return _FakeStream(_FakeResponse(self._lines, self._delay))


COMPLETION_LINES = [
    'data: {"choices":[{"delta":{"content":"A"},"finish_reason":null}]}',
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"mlx":{"generated_tokens":1}}',
    "data: [DONE]",
]


def test_independent_plan_has_no_cancellation_or_stagger():
    plans = harness.plan_group(spec("independent"), prompt="P", max_tokens=8)
    assert [plan.request_id for plan in plans] == [
        f"request-{index:02d}" for index in range(4)]
    assert all(plan.delay_ms == 0 and plan.cancel_after_ms is None for plan in plans)
    assert not any(plan.expected_cancel for plan in plans)


def test_common_prefix_plan_keeps_seed_first():
    plans = harness.plan_group(spec("common_prefix"), prompt="P", max_tokens=8)
    assert plans[0].request_id == "seed"
    assert plans[0].prompt.endswith("REQUEST-SEED")
    assert len(plans) == 5


def test_mixed_plan_staggers_lengths_and_cancels_one_request():
    plans = harness.plan_group(
        spec("mixed"), prompt="LONG", short_prompt="SHORT", max_tokens=8,
        arrival_stagger_ms=25.0, cancel_after_ms=100.0)
    assert [plan.delay_ms for plan in plans] == [0.0, 25.0, 50.0, 75.0]
    assert [plan.prompt.startswith("SHORT") for plan in plans] == [
        False, True, False, True]
    assert [plan.expected_cancel for plan in plans] == [True, False, False, False]
    assert plans[0].cancel_after_ms == 100.0
    assert all(plan.cancel_after_ms is None for plan in plans[1:])


def test_single_client_mixed_plan_does_not_cancel_the_only_request():
    plans = harness.plan_group(
        spec("mixed", concurrency=1), prompt="LONG", short_prompt="SHORT", max_tokens=8,
        arrival_stagger_ms=25.0, cancel_after_ms=100.0)
    assert len(plans) == 1
    assert plans[0].cancel_after_ms is None
    assert not plans[0].expected_cancel


def test_new_traces_uses_multiset_difference():
    before = [{"phase": "decode", "request_ids": ["a"], "batch_size": 1}]
    after = [*before, {"phase": "decode", "request_ids": ["a", "b"], "batch_size": 2}]
    assert harness._new_traces(before, after) == [after[-1]]
    assert harness._new_traces(after, after) == []


def test_counter_delta_reads_scheduler_counters():
    before = {"scheduler": {"cancelled_requests": 2}}
    after = {"scheduler": {"cancelled_requests": 3}}
    assert harness._counter_delta(before, after, "cancelled_requests") == 1


def test_output_parity_detects_run_and_reference_mismatches():
    group = [
        {"requests": [{"request_id": "request-00", "status": "completed", "response": "A"}]},
        {"requests": [{"request_id": "request-00", "status": "completed", "response": "A"}]},
    ]
    assert harness._output_parity(
        group, context=2048, workload="mixed")["status"] == "passed"
    group[1]["requests"][0]["response"] = "B"
    assert harness._output_parity(
        group, context=2048, workload="mixed")["status"] == "failed"
    reference = {"2048:mixed:0:request-00": "C"}
    result = harness._output_parity(
        group, context=2048, workload="mixed", reference_outputs=reference)
    assert result["status"] == "failed"
    assert {item["reason"] for item in result["mismatches"]} == {
        "run-to-run mismatch", "reference mismatch"}


def test_output_parity_compares_each_run_against_its_own_reference():
    group = [
        {"run": 0, "requests": [
            {"request_id": "request-01", "status": "completed", "response": "RUN-0"}]},
        {"run": 1, "requests": [
            {"request_id": "request-01", "status": "completed", "response": "RUN-1"}]},
    ]
    reference = {"2048:mixed:0:request-01": "RUN-0",
                 "2048:mixed:1:request-01": "RUN-1"}
    assert harness._output_parity(
        group, context=2048, workload="mixed",
        reference_outputs=reference)["status"] == "passed"
    reference["2048:mixed:1:request-01"] = "OTHER"
    assert harness._output_parity(
        group, context=2048, workload="mixed",
        reference_outputs=reference)["status"] == "failed"


def test_starved_counts_only_completed_requests_over_budget():
    payloads = [
        {"status": "completed", "metrics": {"model_token_times_ms": [0, 10, 200]}},
        {"status": "completed", "metrics": {"model_token_times_ms": [0, 10, 20]}},
        {"status": "cancelled_expected", "metrics": {}},
    ]
    assert harness._starved(payloads, 100) == 1
    assert harness._starved(payloads, None) == 0


def test_gate_summary_aggregates_runs_and_cancellations():
    group = [
        {"summary": {"aggregate_output_tokens_per_second": 10.0, "failed": 0,
                     "starved_requests": 0, "expected_cancellations": 1,
                     "observed_cancellations": 1},
         "requests": [{"status": "completed", "client_ttft_ms": 100,
                       "metrics": {"model_token_times_ms": [0, 10, 20]}}]},
        {"summary": {"aggregate_output_tokens_per_second": 11.0, "failed": 0,
                     "starved_requests": 0, "expected_cancellations": 1,
                     "observed_cancellations": 1},
         "requests": [{"status": "completed", "client_ttft_ms": 200,
                       "metrics": {"model_token_times_ms": [0, 10, 20]}}]},
    ]
    summary = harness._gate_summary(group, identity={"hardware": "M4"})
    assert summary["aggregate_output_tokens_per_second_by_group"] == [10.0, 11.0]
    assert summary["expected_cancellations"] == 2
    assert summary["observed_cancellations"] == 2
    assert summary["warm_client_ttft_p95_ms"] is not None
    assert summary["model_token_gap_p95_ms"] == 10


def test_gate_profile_maps_mixed_to_cancellation_workload():
    args = SimpleNamespace(
        model="Qwen/Qwen2.5-0.5B", revision="a" * 40,
        inference_mode="experimental_dense_batch", max_new_tokens=16, runs=3,
        cache_type="f16", execution_dtype="float16", ttft_budget_ms=500,
        decode_gap_budget_ms=100, reference=None)
    profile = harness._gate_profile(
        args, context=2048, workload="cancellation", slots=2)
    assert profile.workload == "cancellation"
    assert profile.slots == 2
    assert profile.repeats == 3


def test_jsonable_arguments_converts_paths():
    args = SimpleNamespace(
        model="m", reference=Path("/tmp/reference.json"),
        write_parity=Path("/tmp/parity.json"), output=None)
    arguments = harness._jsonable_arguments(args)
    assert arguments["reference"] == "/tmp/reference.json"
    assert arguments["write_parity"] == "/tmp/parity.json"
    assert arguments["output"] is None


def test_request_classifies_completed_and_cancelled_streams():
    completed = asyncio.run(harness.request(
        _FakeClient(COMPLETION_LINES), model="m", prompt="p", max_tokens=1,
        request_id="r"))
    assert completed["status"] == "completed"
    assert completed["response"] == "A"
    cancelled = asyncio.run(harness.request(
        _FakeClient(COMPLETION_LINES, delay=0.05), model="m", prompt="p", max_tokens=1,
        request_id="r", cancel_after_ms=10))
    assert cancelled["status"] == "cancelled_expected"


def test_execute_group_records_cancellation_and_progress():
    group_spec = harness.RunSpec("m", 2048, 2, "mixed", 0, 2, 0.0, 10.0)
    plans = harness.plan_group(
        group_spec, prompt="P", short_prompt="S", max_tokens=1,
        arrival_stagger_ms=0.0, cancel_after_ms=10.0)
    result = asyncio.run(harness.execute_group(
        _FakeClient(COMPLETION_LINES, delay=0.05), spec=group_spec, plans=plans))
    assert result["summary"]["expected_cancellations"] == 1
    assert result["summary"]["completed"] == 1
    assert result["summary"]["failed"] == 0
