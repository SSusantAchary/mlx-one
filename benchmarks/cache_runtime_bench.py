#!/usr/bin/env python3
"""HTTP qualification harness for the mlx-one Cache Runtime V1.

Start an mlx-one server for one model/backend, then point this script at it.  The
server is intentionally external: each backend needs a fresh process and this
keeps measured work on the actual scheduler and HTTP route.

The harness supports the continuous-batching qualification matrix:

* ``independent`` and ``common_prefix`` preserve the original workloads.
* ``mixed`` mixes prompt lengths, staggers arrivals, and cancels one request
  while it is in flight.
* ``cancellation`` isolates the in-flight cancellation path.

Forward traces are read from ``/v1/runtime`` (the actor exposes them) and the
declared Gate C is evaluated with
:func:`mlx_one.engine.qualification.evaluate_gate_c`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from copy import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from mlx_one.inference_baseline import deterministic_prompt


@dataclass(frozen=True)
class RunSpec:
    model: str
    context_tokens: int
    parallel: int
    workload: str
    run: int
    client_concurrency: int = 8
    arrival_stagger_ms: float = 0.0
    cancel_after_ms: float | None = None


@dataclass(frozen=True)
class RequestPlan:
    request_id: str
    prompt: str
    max_tokens: int
    delay_ms: float = 0.0
    cancel_after_ms: float | None = None
    expected_cancel: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888")
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", help="Model currently loaded by the server")
    model_group.add_argument(
        "--models", help="Comma-separated models, paired with comma-separated --base-urls"
    )
    parser.add_argument(
        "--base-urls", help="Comma-separated server URLs for --models batch execution"
    )
    parser.add_argument(
        "--tokenizer-source", help="Local path or Hugging Face model for prompt sizing"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Resolve tokenizer assets locally only"
    )
    parser.add_argument("--contexts", default="2048,8192")
    parser.add_argument("--allow-long-context", action="store_true")
    parser.add_argument("--api-key-env", help="Environment variable containing the bearer key")
    parser.add_argument("--client-concurrency", type=int, default=8)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--inference-mode", required=True, choices=(
        "reference_dense", "experimental_block", "experimental_dense_batch",
        "paged", "experimental_hybrid_batch"))
    parser.add_argument("--parallel", default="1,2,4,8")
    parser.add_argument(
        "--workloads", default="independent,common_prefix",
        help="Comma-separated workloads: independent, common_prefix, mixed, cancellation",
    )
    parser.add_argument(
        "--arrival-stagger-ms", type=float, default=25.0,
        help="Delay between mixed/cancellation request arrivals",
    )
    parser.add_argument(
        "--cancel-after-ms", type=float, default=100.0,
        help="Cancel one mixed/cancellation request after this delay",
    )
    parser.add_argument(
        "--drain-ms", type=float, default=250.0,
        help="Wait for cancellation and trace publication before sampling runtime",
    )
    parser.add_argument(
        "--gate", action="store_true",
        help="Evaluate the declared Gate C for each context/workload group",
    )
    parser.add_argument(
        "--reference", type=Path,
        help="Reference receipt JSON or native baseline directory",
    )
    parser.add_argument(
        "--write-reference", action="store_true",
        help="Write a reference receipt instead of the full matrix",
    )
    parser.add_argument(
        "--write-parity", type=Path,
        help="Write greedy outputs for cross-concurrency parity",
    )
    parser.add_argument(
        "--parity-reference", type=Path,
        help="Compare greedy outputs against a previous --write-parity file",
    )
    parser.add_argument(
        "--parity-prefix-chars", type=int, default=32,
        help="Compare only this many leading characters; 0 compares the full output",
    )
    parser.add_argument("--ttft-budget-ms", type=float)
    parser.add_argument("--decode-gap-budget-ms", type=float)
    parser.add_argument(
        "--cache-type", default="f16", choices=("f16", "bf16", "q4_0", "q8_0")
    )
    parser.add_argument(
        "--execution-dtype", default="float16",
        choices=("float16", "bfloat16", "float32"),
    )
    parser.add_argument("--shared-prefix-ratio", type=float, default=0.90)
    parser.add_argument(
        "--prompt-style", default="synthetic",
        choices=("synthetic", "instruction", "fixed"),
        help="Prompt generator: numbered synthetic text, instruction wrapper, or fixed text",
    )
    parser.add_argument("--prompt-text", default="What is 2+2? Answer with one number.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def parse_ints(value: str, *, name: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise SystemExit(f"{name} must be a comma-separated list of integers") from exc
    if not values or any(item < 1 for item in values):
        raise SystemExit(f"{name} must contain positive integers")
    return values


def parse_strings(value: str, *, name: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    if not values:
        raise SystemExit(f"{name} must contain at least one value")
    return values


def load_tokenizer(source: str, *, offline: bool) -> Any:
    """Load tokenizer assets without constructing an MLX model."""

    from mlx_one.text.loading import _load_tokenizer, _resolve, resolve_text_model_type

    root = _resolve(source, revision=None, offline=offline, cache_dir=None)
    return _load_tokenizer(root, resolve_text_model_type(root, offline=True))


async def runtime(client: httpx.AsyncClient) -> dict[str, Any]:
    response = await client.get("/v1/runtime")
    response.raise_for_status()
    return response.json()


async def runtime_snapshot(client: httpx.AsyncClient) -> tuple[dict[str, Any], list[dict]]:
    payload = await runtime(client)
    traces = payload.get("scheduler", {}).get("forward_traces") or []
    return payload, traces


def authentication_headers(variable):
    if variable is None:
        return {}
    value = os.environ.get(variable)
    if not value:
        raise SystemExit("API key environment variable is unset or empty")
    return {"Authorization": "Bearer " + value}


def request_messages(prompt):
    return [{"role": "user", "content": prompt}]


def instruction_prompt(tokenizer, target_tokens: int, *, suffix: str = "") -> str:
    context = deterministic_prompt(tokenizer, max(target_tokens - 64, 1))
    return (
        "Use the context to answer the question. Reply with only the three values.\n"
        f"CONTEXT:\n{context}\n"
        "QUESTION: What are the final PROJECT ID, OWNER, and CHECKSUM?\n"
        f"ANSWER:{suffix}"
    )


def make_prompt(args, tokenizer, target_tokens: int, *, suffix: str = "") -> str:
    if args.prompt_style == "fixed":
        return args.prompt_text
    if args.prompt_style == "instruction":
        return instruction_prompt(tokenizer, target_tokens, suffix=suffix)
    return (deterministic_prompt(tokenizer, target_tokens, suffix=suffix)
            + "\nReturn only the final PROJECT ID, OWNER, and CHECKSUM.")


def exact_prefix_metadata(tokenizer, template, prompts):
    import hashlib

    arrays = [tuple(tokenizer.encode(template.render(request_messages(p)))) for p in prompts]
    shared = min(map(len, arrays), default=0)
    for index in range(shared):
        if len({ids[index] for ids in arrays}) > 1:
            shared = index
            break
    return {"verified_common_prefix_tokens": shared,
            "actual_rendered_lengths": [len(ids) for ids in arrays],
            "rendered_token_sha256": [hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                                      for ids in arrays]}


def plan_group(
    spec: RunSpec,
    *,
    prompt: str,
    short_prompt: str | None = None,
    max_tokens: int,
    arrival_stagger_ms: float = 0.0,
    cancel_after_ms: float | None = None,
) -> list[RequestPlan]:
    """Build the request lifecycle for one measured group.

    ``common_prefix`` keeps the original seed-then-followers ordering so the
    prefix cache is populated before the measured requests.  ``mixed`` and
    ``cancellation`` stagger arrivals and cancel the first request while it is
    still in flight; the remaining requests must keep making progress.
    """

    if spec.workload == "common_prefix":
        plans = [RequestPlan("seed", prompt + "\nREQUEST-SEED", max_tokens)]
        plans.extend(
            RequestPlan(f"request-{index:02d}", prompt + f"\nREQUEST-{index:02d}", max_tokens)
            for index in range(spec.client_concurrency)
        )
        return plans
    cancel_index = (
        0
        if spec.workload in {"mixed", "cancellation"} and spec.client_concurrency > 1
        else None
    )
    plans = []
    for index in range(spec.client_concurrency):
        text = prompt
        if spec.workload == "mixed" and short_prompt is not None and index % 2:
            text = short_prompt
        plans.append(
            RequestPlan(
                f"request-{index:02d}",
                text + f"\nREQUEST-{index:02d}",
                max_tokens,
                delay_ms=(
                    index * arrival_stagger_ms
                    if spec.workload in {"mixed", "cancellation"}
                    else 0.0
                ),
                cancel_after_ms=cancel_after_ms if index == cancel_index else None,
                expected_cancel=index == cancel_index,
            )
        )
    return plans


async def request(
    client,
    *,
    model,
    prompt,
    max_tokens,
    request_id="",
    cancel_after_ms=None,
):
    started = time.perf_counter()
    arrivals, parts, metrics = [], [], {}
    done = finished = False

    async def consume():
        nonlocal done, finished, metrics
        async with client.stream("POST", "/v1/chat/completions", json={
            "model": model, "messages": request_messages(prompt), "temperature": 0,
            "max_tokens": max_tokens, "stream": True,
        }) as response:
            if response.status_code >= 400:
                return {"status": "unsupported" if response.status_code == 400 else "failed",
                        "http_status": response.status_code, "request_id": request_id,
                        "started_at": started, "ended_at": time.perf_counter()}
            async for line in response.aiter_lines():
                if line == "data: [DONE]":
                    done = True
                    break
                if not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    return {"status": "failed", "reason": "server streaming error",
                            "request_id": request_id, "started_at": started,
                            "ended_at": time.perf_counter()}
                choice = event.get("choices", [{}])[0]
                delta = choice.get("delta", {})
                text = delta.get("content", "") + delta.get("reasoning_content", "")
                if text:
                    arrivals.append(time.perf_counter())
                    parts.append(text)
                if event.get("mlx") is not None:
                    metrics = event["mlx"]
                finished |= choice.get("finish_reason") is not None
        return {"status": "completed" if done and finished and metrics else "failed",
                "client_latency_ms": (time.perf_counter() - started) * 1000,
                "client_ttft_ms": (arrivals[0] - started) * 1000 if arrivals else None,
                "sse_delivery_gaps_ms": [(b - a) * 1000 for a, b in
                                         zip(arrivals, arrivals[1:], strict=False)],
                "response": "".join(parts), "metrics": metrics,
                "request_id": request_id, "started_at": started,
                "ended_at": time.perf_counter()}

    if cancel_after_ms is None:
        try:
            return await consume()
        except (httpx.HTTPError, ValueError):
            return {"status": "failed", "reason": "HTTP transport or stream parsing failure",
                    "request_id": request_id, "started_at": started,
                    "ended_at": time.perf_counter()}

    task = asyncio.create_task(consume())
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=cancel_after_ms / 1000)
    except asyncio.TimeoutError:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, httpx.HTTPError, ValueError):
            pass
        return {"status": "cancelled_expected", "request_id": request_id,
                "client_latency_ms": (time.perf_counter() - started) * 1000,
                "cancelled_after_ms": cancel_after_ms, "started_at": started,
                "ended_at": time.perf_counter()}
    except (httpx.HTTPError, ValueError):
        return {"status": "failed", "reason": "HTTP transport or stream parsing failure",
                "request_id": request_id, "started_at": started,
                "ended_at": time.perf_counter()}


async def _run_plan(client, spec: RunSpec, plan: RequestPlan) -> dict[str, Any]:
    if plan.delay_ms:
        await asyncio.sleep(plan.delay_ms / 1000)
    return await request(
        client,
        model=spec.model,
        prompt=plan.prompt,
        max_tokens=plan.max_tokens,
        request_id=plan.request_id,
        cancel_after_ms=plan.cancel_after_ms,
    )


def _model_gaps(metrics: dict[str, Any]) -> list[float]:
    times = metrics.get("model_token_times_ms") or ()
    return [b - a for a, b in zip(times, times[1:], strict=False)]


def _request_gap_p95(metrics: dict[str, Any]) -> float | None:
    value = metrics.get("model_token_gap_p95_ms")
    if value is not None:
        return value
    gaps = _model_gaps(metrics)
    return percentile(gaps, .95) if gaps else None


def _starved(payloads: list[dict[str, Any]], budget_ms: float | None) -> int:
    if budget_ms is None:
        return 0
    count = 0
    for payload in payloads:
        if payload["status"] != "completed":
            continue
        gap = _request_gap_p95(payload.get("metrics", {}))
        if gap is not None and gap > budget_ms:
            count += 1
    return count


async def execute_group(
    client: httpx.AsyncClient,
    *,
    spec: RunSpec,
    plans: list[RequestPlan],
    tokenizer=None,
    template=None,
    decode_gap_budget_ms: float | None = None,
) -> dict[str, Any]:
    token_metadata = (
        exact_prefix_metadata(tokenizer, template, [plan.prompt for plan in plans])
        if tokenizer
        else {}
    )
    if spec.workload == "common_prefix":
        seed = await _run_plan(client, spec, plans[0])
        followers = await asyncio.gather(*(_run_plan(client, spec, plan) for plan in plans[1:]))
        payloads = [seed, *followers]
    else:
        payloads = await asyncio.gather(*(_run_plan(client, spec, plan) for plan in plans))
    completed = [item for item in payloads if item["status"] == "completed"]
    failed = [item for item in payloads
              if item["status"] not in {"completed", "cancelled_expected"}]
    ttft = [item["client_ttft_ms"] for item in completed
            if item.get("client_ttft_ms") is not None]
    gaps = [gap for item in completed
            if (gap := _request_gap_p95(item.get("metrics", {}))) is not None]
    started = min((item["started_at"] for item in payloads), default=None)
    ended = max((item["ended_at"] for item in payloads), default=None)
    wall = (ended - started) if started is not None and ended is not None else None
    tokens = sum((item.get("metrics", {}).get("generated_tokens") or 0)
                 for item in completed)
    return {
        **asdict(spec),
        "tokenization": token_metadata,
        "requests": payloads,
        "summary": {
            "completed": len(completed),
            "failed": len(failed),
            "expected_cancellations": sum(plan.expected_cancel for plan in plans),
            "observed_cancellations": 0,
            "starved_requests": _starved(payloads, decode_gap_budget_ms),
            "aggregate_output_tokens_per_second": (
                tokens / wall if wall and wall > 0 else None),
            "actual_prefill_tokens": sum(
                item.get("metrics", {}).get("actual_prefill_tokens", 0) or 0
                for item in completed),
            "client_ttft_p95_ms": percentile(ttft, .95),
            "rejected_or_failed": len(payloads) - len(completed),
            "latency_p50_ms": percentile(
                [item["client_latency_ms"] for item in completed
                 if item.get("client_latency_ms") is not None], 0.50),
            "latency_p95_ms": percentile(
                [item["client_latency_ms"] for item in completed
                 if item.get("client_latency_ms") is not None], 0.95),
            "ttft_p50_ms": percentile(ttft, 0.50),
            "ttft_p95_ms": percentile(ttft, 0.95),
            "model_token_gap_p95_ms": percentile(gaps, 0.95),
            "prefix_tokens_reused": sum(
                item.get("metrics", {}).get("reused_prompt_tokens", 0) or 0
                for item in completed),
            "prefill_tokens_avoided": sum(
                item.get("metrics", {}).get("avoided_prefill_tokens", 0) or 0
                for item in completed),
        },
    }


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    index = max(round(fraction * 100) - 1, 0)
    return statistics.quantiles(values, n=100, method="inclusive")[index]


def _trace_key(trace: dict[str, Any]) -> str:
    return json.dumps(trace, sort_keys=True, separators=(",", ":"))


def _new_traces(before: list[dict], after: list[dict]) -> list[dict]:
    remaining = Counter(_trace_key(trace) for trace in before)
    result = []
    for trace in after:
        key = _trace_key(trace)
        if remaining[key]:
            remaining[key] -= 1
        else:
            result.append(trace)
    return result


def _counter_delta(before: dict[str, Any], after: dict[str, Any], key: str) -> int:
    return int(after.get("scheduler", {}).get(key, 0)) - int(
        before.get("scheduler", {}).get(key, 0))


def _identity(runtime_payload: dict[str, Any]) -> dict[str, Any]:
    scope = runtime_payload.get("inference", {}).get("scope", {})
    return {
        "hardware": scope.get("hardware"),
        "source": scope.get("source_revision"),
        "weight_precision": scope.get("weight_precision"),
        "cache_precision": scope.get("cache_precision"),
        "mlx_version": scope.get("mlx_version"),
    }


def _parity_key(context: int, workload: str, request_id: str, run: int = 0) -> str:
    return f"{context}:{workload}:{run}:{request_id}"


def _output_parity(
    group: list[dict[str, Any]],
    *,
    context: int,
    workload: str,
    reference_outputs: dict[str, str] | None = None,
    prefix_chars: int | None = None,
) -> dict[str, Any]:
    def comparable(text: str) -> str:
        return text if prefix_chars is None else text[:prefix_chars]

    mismatches = []
    outputs: dict[tuple[int, str], list[str]] = {}
    for result in group:
        run = int(result.get("run", 0))
        for payload in result["requests"]:
            if payload["status"] != "completed":
                continue
            outputs.setdefault((run, payload["request_id"]), []).append(
                comparable(payload.get("response", "")))
    for (run, request_id), texts in outputs.items():
        if len(set(texts)) > 1:
            mismatches.append({"request_id": request_id, "run": run,
                               "reason": "run-to-run mismatch"})
        if reference_outputs is not None:
            expected = reference_outputs.get(
                _parity_key(context, workload, request_id, run))
            if expected is None:
                mismatches.append({"request_id": request_id, "run": run,
                                   "reason": "missing reference"})
            elif any(text != comparable(expected) for text in texts):
                mismatches.append({"request_id": request_id, "run": run,
                                   "reason": "reference mismatch"})
    return {"status": "passed" if not mismatches else "failed",
            "mismatches": mismatches, "compared_requests": len(outputs),
            "prefix_chars": prefix_chars}


def _gate_profile(args: argparse.Namespace, *, context: int, workload: str, slots: int):
    from mlx_one.inference_baseline import BaselineProfile

    return BaselineProfile(
        model_id=args.model,
        revision=args.revision,
        inference_mode=args.inference_mode,
        context_tokens=context,
        slots=slots,
        output_tokens=args.max_new_tokens,
        repeats=args.runs,
        seed=0,
        workload=workload,
        cache_type=args.cache_type,
        execution_dtype=args.execution_dtype,
        ttft_budget_ms=args.ttft_budget_ms,
        decode_gap_budget_ms=args.decode_gap_budget_ms,
        reference_run=str(args.reference) if args.reference else None,
    )


def _gate_summary(group: list[dict[str, Any]], *, identity: dict[str, Any]) -> dict[str, Any]:
    rates = [result["summary"]["aggregate_output_tokens_per_second"] for result in group]
    ttft = [payload["client_ttft_ms"] for result in group for payload in result["requests"]
            if payload["status"] == "completed" and payload.get("client_ttft_ms") is not None]
    gaps = [gap for result in group for payload in result["requests"]
            if payload["status"] == "completed"
            and (gap := _request_gap_p95(payload.get("metrics", {}))) is not None]
    return {
        "aggregate_output_tokens_per_second_by_group": rates,
        "warm_client_ttft_p95_ms": percentile(ttft, .95),
        "model_token_gap_p95_ms": percentile(gaps, .95),
        "failed": sum(result["summary"]["failed"] for result in group),
        "starved_requests": sum(result["summary"]["starved_requests"] for result in group),
        "expected_cancellations": sum(
            result["summary"]["expected_cancellations"] for result in group),
        "observed_cancellations": sum(
            result["summary"]["observed_cancellations"] for result in group),
        "identity": identity,
    }


def load_gate_reference(path: Path | None, key: str) -> dict[str, Any] | None:
    if path is None:
        return None
    root = Path(path)
    if root.is_dir():
        from mlx_one.inference_qualification import load_reference

        return load_reference(root)
    data = json.loads(root.read_text())
    groups = data.get("groups")
    if groups is not None:
        return groups.get(key)
    return data


def _gate_workload(workload: str) -> str:
    return "cancellation" if workload in {"mixed", "cancellation"} else "batching"


def _evaluate_gates(
    args: argparse.Namespace,
    results: list[dict[str, Any]],
    contexts: tuple[int, ...],
    workloads: tuple[str, ...],
    slots: int,
) -> list[dict[str, Any]]:
    from mlx_one.engine.qualification import evaluate_gate_c

    reference_outputs = (
        json.loads(args.parity_reference.read_text()) if args.parity_reference else None)
    gates = []
    for context in contexts:
        for workload in workloads:
            group = [result for result in results
                     if result["context_tokens"] == context and result["workload"] == workload]
            if not group:
                continue
            profile = _gate_profile(
                args, context=context, workload=_gate_workload(workload), slots=slots)
            summary = _gate_summary(group, identity=_identity(group[0]["runtime_after"]))
            traces = [trace for result in group for trace in result["traces"]]
            reference = load_gate_reference(args.reference, f"{context}:{workload}")
            parity = _output_parity(
                group, context=context, workload=workload,
                reference_outputs=reference_outputs,
                prefix_chars=args.parity_prefix_chars or None)
            try:
                gate = evaluate_gate_c(profile, summary, traces, parity, reference)
            except ValueError as exc:
                gate = {"status": "failed", "reason": str(exc),
                        "qualification_promoted": False}
            gate.update({"context_tokens": context, "workload": workload,
                         "parallel": slots})
            gates.append(gate)
    return gates


def _reference_payload(
    args: argparse.Namespace,
    results: list[dict[str, Any]],
    contexts: tuple[int, ...],
    workloads: tuple[str, ...],
    slots: int,
) -> dict[str, Any]:
    groups = {}
    for context in contexts:
        for workload in workloads:
            group = [result for result in results
                     if result["context_tokens"] == context and result["workload"] == workload]
            if not group:
                continue
            profile = _gate_profile(
                args, context=context, workload=_gate_workload(workload), slots=slots)
            summary = _gate_summary(group, identity=_identity(group[0]["runtime_after"]))
            groups[f"{context}:{workload}"] = {
                "profile": profile.to_dict(),
                "identity": summary["identity"],
                "summary": summary,
            }
    return {"schema": "mlx-one-http-reference-v1", "groups": groups}


def _jsonable_arguments(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    endpoint = urlsplit(args.base_url)
    if endpoint.username or endpoint.password or endpoint.query:
        raise SystemExit("benchmark URLs must not contain credentials or query parameters")
    tokenizer = load_tokenizer(args.tokenizer_source or args.model, offline=args.offline)
    from mlx_one.text.chat import ChatTemplate
    from mlx_one.text.loading import _resolve, resolve_text_model_type

    root = _resolve(args.tokenizer_source or args.model, revision=args.revision,
                    offline=args.offline, cache_dir=None)
    template = ChatTemplate.from_directory(root, resolve_text_model_type(root, offline=True),
                                           tokenizer)
    contexts = parse_ints(args.contexts, name="--contexts")
    if any(v > 8192 for v in contexts) and not args.allow_long_context:
        raise SystemExit("long contexts require --allow-long-context and safe server admission")
    if args.runs < 3 or args.client_concurrency < 1:
        raise SystemExit("require three repetitions and positive client concurrency")
    parallel_values = parse_ints(args.parallel, name="--parallel")
    workloads = parse_strings(args.workloads, name="--workloads")
    unknown = set(workloads) - {"independent", "common_prefix", "mixed", "cancellation"}
    if unknown:
        raise SystemExit(f"unknown workloads: {', '.join(sorted(unknown))}")
    if not 0 < args.shared_prefix_ratio < 1:
        raise SystemExit("--shared-prefix-ratio must be between zero and one")
    if args.arrival_stagger_ms < 0 or args.cancel_after_ms <= 0 or args.drain_ms < 0:
        raise SystemExit("arrival, cancellation, and drain timings must be nonnegative")
    limits = httpx.Timeout(args.timeout)
    async with httpx.AsyncClient(base_url=args.base_url.rstrip("/"), timeout=limits,
                                 headers=authentication_headers(args.api_key_env)) as client:
        before = await runtime(client)
        inference = before.get("inference", {})
        scope = inference.get("scope", {})
        if (inference.get("engine_mode") != args.inference_mode
                or scope.get("revision") != args.revision):
            raise SystemExit("server execution mode or checkpoint revision mismatch")
        configured_parallel = int(before.get("scheduler", {}).get("parallel_slots", 1))
        if any(value != configured_parallel for value in parallel_values):
            raise SystemExit(
                "the server is configured for parallel="
                f"{configured_parallel}; run one server process per --parallel value"
            )
        results = []
        parity_outputs = {}
        for context in contexts:
            shared = make_prompt(
                args, tokenizer, int(context * args.shared_prefix_ratio))
            for workload in workloads:
                for parallel in parallel_values:
                    for run in range(args.runs):
                        prompt = (
                            shared if workload == "common_prefix"
                            else make_prompt(args, tokenizer, context, suffix=f"\nRUN-{run}"))
                        short_prompt = (
                            make_prompt(
                                args, tokenizer, max(context // 4, 1),
                                suffix=f"\nRUN-{run}-SHORT")
                            if workload == "mixed" else None)
                        spec = RunSpec(
                            args.model, context, parallel, workload, run,
                            args.client_concurrency, args.arrival_stagger_ms,
                            args.cancel_after_ms)
                        plans = plan_group(
                            spec, prompt=prompt, short_prompt=short_prompt,
                            max_tokens=args.max_new_tokens,
                            arrival_stagger_ms=args.arrival_stagger_ms,
                            cancel_after_ms=args.cancel_after_ms)
                        before_runtime, before_traces = await runtime_snapshot(client)
                        result = await execute_group(
                            client, spec=spec, plans=plans, tokenizer=tokenizer,
                            template=template,
                            decode_gap_budget_ms=args.decode_gap_budget_ms)
                        await asyncio.sleep(args.drain_ms / 1000)
                        after_runtime, after_traces = await runtime_snapshot(client)
                        result["traces"] = _new_traces(before_traces, after_traces)
                        result["summary"]["observed_cancellations"] = _counter_delta(
                            before_runtime, after_runtime, "cancelled_requests")
                        result["runtime_after"] = after_runtime
                        results.append(result)
                        for payload in result["requests"]:
                            if payload["status"] == "completed":
                                parity_outputs[_parity_key(
                                    context, workload, payload["request_id"],
                                    result["run"])] = (
                                    payload.get("response", ""))
        after = await runtime(client)
    arguments = _jsonable_arguments(args)
    arguments["output"] = str(args.output) if args.output else None
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware_metadata(),
        "server_runtime_before": before,
        "server_runtime_after": after,
        "arguments": arguments,
        "results": results,
    }
    if args.write_parity:
        args.write_parity.parent.mkdir(parents=True, exist_ok=True)
        args.write_parity.write_text(json.dumps(parity_outputs, indent=2, sort_keys=True))
    if args.write_reference:
        payload = _reference_payload(args, results, contexts, workloads, configured_parallel)
    elif args.gate and args.inference_mode != "reference_dense":
        payload["gates"] = _evaluate_gates(
            args, results, contexts, workloads, configured_parallel)
    return payload


def hardware_metadata() -> dict[str, str]:
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "mlx_one_commit": git_revision(),
    }


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    args = parse_args()
    if args.models is None:
        payload: dict[str, Any] = asyncio.run(main_async(args))
    else:
        models = parse_strings(args.models, name="--models")
        if args.base_urls is None:
            raise SystemExit("--models requires one --base-urls entry per model")
        base_urls = parse_strings(args.base_urls, name="--base-urls")
        if len(models) != len(base_urls):
            raise SystemExit("--models and --base-urls must have the same number of entries")
        matrices = []
        for model, base_url in zip(models, base_urls, strict=True):
            matrix_args = copy(args)
            matrix_args.model = model
            matrix_args.base_url = base_url
            matrices.append(asyncio.run(main_async(matrix_args)))
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "models": models,
            "matrices": matrices,
        }
    destination = args.output or (
        Path("benchmarks/results") / f"cache_runtime_{int(time.time())}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
