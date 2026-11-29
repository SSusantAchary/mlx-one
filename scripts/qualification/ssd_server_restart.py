#!/usr/bin/env python3
"""Authenticated SSD prefix reuse across two real server processes.

Starts a server, warms it, records a cold request, stops it, starts a second
server against the same persistent directory, and verifies that the same
authenticated client restores the prefix from SSD (lower TTFT, identical
output) while a different client gets zero reuse.

The orchestration is split from the transport so the lifecycle can be unit
tested with fakes; ``main`` wires the real subprocess and HTTP clients.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx


class ServerHandle(Protocol):
    def stop(self) -> None: ...


@dataclass(frozen=True)
class RequestResult:
    text: str
    ttft_ms: float
    matched_prefix_tokens: int
    avoided_prefill_tokens: int
    prefix_publications: int
    prefix_storage_tier: str | None
    completed: bool


@dataclass(frozen=True)
class RestartReceipt:
    cold_ttft_ms: float
    restored_ttft_ms: float
    isolated_ttft_ms: float
    cold_output: str
    restored_output: str
    cold_matched_tokens: int
    cold_avoided_prefill: int
    restored_matched_tokens: int
    restored_avoided_prefill: int
    restored_storage_tier: str | None
    isolated_matched_tokens: int
    isolated_avoided_prefill: int
    ssd_hits: int
    ssd_entries: int
    streams_completed: bool
    output_parity: bool
    ttft_improved: bool
    client_isolated: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cold_ttft_ms": self.cold_ttft_ms,
            "restored_ttft_ms": self.restored_ttft_ms,
            "isolated_ttft_ms": self.isolated_ttft_ms,
            "cold_matched_tokens": self.cold_matched_tokens,
            "cold_avoided_prefill": self.cold_avoided_prefill,
            "restored_matched_tokens": self.restored_matched_tokens,
            "restored_avoided_prefill": self.restored_avoided_prefill,
            "restored_storage_tier": self.restored_storage_tier,
            "isolated_matched_tokens": self.isolated_matched_tokens,
            "isolated_avoided_prefill": self.isolated_avoided_prefill,
            "ssd_hits": self.ssd_hits,
            "ssd_entries": self.ssd_entries,
            "streams_completed": self.streams_completed,
            "output_parity": self.output_parity,
            "ttft_improved": self.ttft_improved,
            "client_isolated": self.client_isolated,
            "passed": self.passed,
        }


def _metric(payload: dict[str, Any], key: str) -> int:
    value = (payload.get("mlx") or {}).get(key)
    if value is None:
        raise RuntimeError(f"terminal metrics missing {key}")
    return int(value)


def parse_stream(lines: list[str]) -> tuple[str, dict[str, Any], bool, str | None]:
    """Return (text, metrics, completed, error) from an SSE stream.

    ``completed`` requires an explicit ``finish_reason`` event. A bare
    ``[DONE]`` sentinel is not a completion signal, and metrics are only
    accepted from that terminal event.
    """
    parts: list[str] = []
    metrics: dict[str, Any] = {}
    completed = False
    error: str | None = None
    for line in lines:
        if not line.startswith("data: "):
            continue
        body = line[6:]
        if body == "[DONE]":
            break
        event = json.loads(body)
        if event.get("error") is not None:
            error = str(event["error"])
            break
        choice = (event.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        text = delta.get("content", "") + delta.get("reasoning_content", "")
        if text:
            parts.append(text)
        if choice.get("finish_reason"):
            completed = True
            if event.get("mlx") is not None:
                metrics = event["mlx"]
    return "".join(parts), metrics, completed, error


def request(
    client: httpx.Client,
    *,
    model: str,
    api_key: str,
    prompt: str,
    max_tokens: int,
) -> RequestResult:
    started = time.perf_counter()
    first: float | None = None
    lines: list[str] = []
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": True,
        },
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if first is None and line.startswith("data: "):
                body = line[6:]
                if body != "[DONE]":
                    event = json.loads(body)
                    delta = ((event.get("choices") or [{}])[0].get("delta") or {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        first = time.perf_counter()
            lines.append(line)
    text, metrics, completed, error = parse_stream(lines)
    if error is not None:
        raise RuntimeError(f"stream error: {error}")
    if not completed:
        raise RuntimeError("stream ended without a completion signal")
    if first is None:
        raise RuntimeError("stream produced no nonempty content chunk")
    return RequestResult(
        text=text,
        ttft_ms=(first - started) * 1000,
        matched_prefix_tokens=_metric({"mlx": metrics}, "matched_prefix_tokens"),
        avoided_prefill_tokens=_metric({"mlx": metrics}, "avoided_prefill_tokens"),
        prefix_publications=_metric({"mlx": metrics}, "prefix_publications"),
        prefix_storage_tier=metrics.get("prefix_storage_tier"),
        completed=completed,
    )


def runtime(client: httpx.Client, *, api_key: str) -> dict[str, Any]:
    response = client.get("/v1/runtime", headers={"Authorization": f"Bearer {api_key}"})
    response.raise_for_status()
    return response.json()


def cold_prefix_stats(payload: dict[str, Any]) -> dict[str, Any]:
    return (payload.get("inference") or {}).get("cold_prefix") or {}


def evaluate_restart(
    *,
    cold: RequestResult,
    restored: RequestResult,
    isolated: RequestResult,
    runtime_after: dict[str, Any],
) -> RestartReceipt:
    stats = cold_prefix_stats(runtime_after)
    parity = cold.text == restored.text and bool(cold.text)
    improved = restored.ttft_ms < cold.ttft_ms
    streams_completed = cold.completed and restored.completed and isolated.completed
    cold_clean = (
        cold.matched_prefix_tokens == 0
        and cold.avoided_prefill_tokens == 0
    )
    restored_adopted = (
        restored.matched_prefix_tokens > 0
        and restored.avoided_prefill_tokens > 0
        and restored.prefix_storage_tier == "ssd"
    )
    isolated_ok = (
        isolated.matched_prefix_tokens == 0
        and isolated.avoided_prefill_tokens == 0
    )
    passed = bool(
        parity
        and improved
        and streams_completed
        and cold_clean
        and restored_adopted
        and isolated_ok
        and int(stats.get("hits", 0)) >= 1
    )
    return RestartReceipt(
        cold_ttft_ms=cold.ttft_ms,
        restored_ttft_ms=restored.ttft_ms,
        isolated_ttft_ms=isolated.ttft_ms,
        cold_output=cold.text,
        restored_output=restored.text,
        cold_matched_tokens=cold.matched_prefix_tokens,
        cold_avoided_prefill=cold.avoided_prefill_tokens,
        restored_matched_tokens=restored.matched_prefix_tokens,
        restored_avoided_prefill=restored.avoided_prefill_tokens,
        restored_storage_tier=restored.prefix_storage_tier,
        isolated_matched_tokens=isolated.matched_prefix_tokens,
        isolated_avoided_prefill=isolated.avoided_prefill_tokens,
        ssd_hits=int(stats.get("hits", 0)),
        ssd_entries=int(stats.get("entries", 0)),
        streams_completed=streams_completed,
        output_parity=parity,
        ttft_improved=improved,
        client_isolated=isolated_ok,
        passed=passed,
    )


def run_restart(
    *,
    start_server: Callable[[], ServerHandle],
    client_factory: Callable[[str], httpx.Client],
    model: str,
    client_a_key: str,
    client_b_key: str,
    prompt: str,
    warmup_prompt: str,
    max_tokens: int,
) -> RestartReceipt:
    """Drive the two-process lifecycle with injected transport."""
    server = start_server()
    try:
        with client_factory("http://127.0.0.1:0") as client:
            request(client, model=model, api_key=client_a_key,
                    prompt=warmup_prompt, max_tokens=max_tokens)
            cold = request(client, model=model, api_key=client_a_key,
                           prompt=prompt, max_tokens=max_tokens)
    finally:
        server.stop()

    server = start_server()
    try:
        with client_factory("http://127.0.0.1:0") as client:
            request(client, model=model, api_key=client_a_key,
                    prompt=warmup_prompt, max_tokens=max_tokens)
            restored = request(client, model=model, api_key=client_a_key,
                               prompt=prompt, max_tokens=max_tokens)
            isolated = request(client, model=model, api_key=client_b_key,
                               prompt=prompt, max_tokens=max_tokens)
            after = runtime(client, api_key=client_a_key)
    finally:
        server.stop()

    return evaluate_restart(cold=cold, restored=restored, isolated=isolated,
                            runtime_after=after)


class _SubprocessServer:
    def __init__(self, command: list[str], base_url: str, log: Path) -> None:
        self._log = log.open("w")
        self._process = subprocess.Popen(command, stdout=self._log, stderr=subprocess.STDOUT)
        self._base_url = base_url

    def wait_ready(self, timeout: float = 180.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError("server exited before becoming ready")
            try:
                httpx.get(f"{self._base_url}/v1/runtime", timeout=1.0)
                return
            except httpx.HTTPError:
                time.sleep(0.2)
        raise TimeoutError("server did not become ready")

    def stop(self) -> None:
        self._process.terminate()
        try:
            self._process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._log.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlx-one", default=".venv/bin/mlx-one")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--revision", default="060db6499f32faf8b98477b0a26969ef7d8b9987")
    parser.add_argument("--port", type=int, default=8890)
    parser.add_argument("--ssd-dir", type=Path, required=True)
    parser.add_argument("--ssd-mib", type=int, default=64)
    parser.add_argument("--principal-secret", default="qualification-secret")
    parser.add_argument("--client-a-key", default="client-a-key")
    parser.add_argument("--client-b-key", default="client-b-key")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.ssd_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{args.port}"
    prompt = "The quick brown fox jumps over the lazy dog. " * 24
    warmup = "Warm the runtime with an unrelated sentence. " * 8

    def start_server() -> ServerHandle:
        command = [
            args.mlx_one, "serve", args.model,
            "--revision", args.revision,
            "--inference-mode", "reference_dense",
            "--parallel", "1",
            "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--execution-dtype", "float16",
            "--ssd-cache-dir", str(args.ssd_dir),
            "--ssd-cache-mib", str(args.ssd_mib),
            "--principal-secret", args.principal_secret,
            "--api-key", args.client_a_key,
            "--api-key", args.client_b_key,
            "--port", str(args.port),
            "--offline",
        ]
        server = _SubprocessServer(command, base_url, args.ssd_dir.with_suffix(".log"))
        server.wait_ready()
        return server

    def client_factory(_: str) -> httpx.Client:
        return httpx.Client(base_url=base_url, timeout=httpx.Timeout(600.0))

    receipt = run_restart(
        start_server=start_server,
        client_factory=client_factory,
        model=args.model,
        client_a_key=args.client_a_key,
        client_b_key=args.client_b_key,
        prompt=prompt,
        warmup_prompt=warmup,
        max_tokens=args.max_tokens,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt.to_dict(), indent=2, sort_keys=True))
    print(json.dumps(receipt.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
