"""Read-only MLX-One runtime monitor and portable telemetry captures."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import click
import httpx

CAPTURE_FORMAT = "mlx-one-monitor/v1"
HISTORY_LIMIT = 300
_CAPTURE_LIMIT = 4 * 1024 * 1024
_MAX_TIMESTAMP = 253402214400
_STATUSES = {"Done", "Failed", "Cancelled", "Timed out"}
_LABEL_FIELDS = {
    "model", "chip", "mode", "cache_backend", "pressure", "generation_phase", "gpu_name",
}
_HARDWARE_FIELDS = (
    "gpu_name", "gpu_cores", "gpu_load_pct", "gpu_unified_bytes", "vram_used_bytes",
    "vram_total_bytes", "gpu_temp_c", "power_w", "pcie_gbps", "memory_gbps", "cpu_pct",
    "disk_pct",
    "disk_read_bytes_per_second", "disk_write_bytes_per_second", "system_ram_used_bytes",
    "system_ram_total_bytes",
)


class MonitorConnectionError(ValueError):
    """The target could not accept a connection."""


def _label(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return "".join(char for char in value[:180] if char.isprintable()) or None


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if 0 <= value <= 1e20 and math.isfinite(value) else None


def _section(payload: dict, key: str) -> dict:
    value = payload.get(key)
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class RecentRequest:
    finished_at: float
    status: str | None = None
    prompt: str | None = None
    prompt_tokens: int | None = None
    reused_tokens: int | None = None
    generated_tokens: int | None = None
    decode_rate: float | None = None
    duration_ms: float | None = None

    @classmethod
    def from_row(cls, row: Any) -> RecentRequest | None:
        if not isinstance(row, dict):
            return None
        timestamp = _number(row.get("finished_at"))
        if timestamp is None or timestamp > _MAX_TIMESTAMP:
            return None
        status = _label(row.get("status"))
        return cls(
            finished_at=timestamp,
            status=status if status in _STATUSES else None,
            prompt=_label(row.get("prompt")),
            prompt_tokens=_number(row.get("prompt_tokens")),
            reused_tokens=_number(row.get("reused_tokens")),
            generated_tokens=_number(row.get("generated_tokens")),
            decode_rate=_number(row.get("decode_rate")),
            duration_ms=_number(row.get("duration_ms")),
        )


@dataclass(frozen=True)
class MonitorSample:
    sampled_at: float
    model: str | None = None
    chip: str | None = None
    mode: str | None = None
    cache_backend: str | None = None
    pressure: str | None = None
    active: int | None = None
    slots: int | None = None
    queued: int | None = None
    queue_capacity: int | None = None
    completed: int | None = None
    cancelled: int | None = None
    failed: int | None = None
    decode_rate: float | None = None
    ttft_ms: float | None = None
    token_gap_p95_ms: float | None = None
    queue_ms: float | None = None
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    generation_budget: int | None = None
    generation_phase: str | None = None
    context_used: int | None = None
    context_capacity: int | None = None
    memory_bytes: int | None = None
    memory_peak_bytes: int | None = None
    memory_budget_bytes: int | None = None
    kv_bytes: int | None = None
    prefix_entries: int | None = None
    prefix_hits: int | None = None
    prefix_misses: int | None = None
    reused_tokens: int | None = None
    gpu_name: str | None = None
    gpu_cores: int | None = None
    gpu_load_pct: float | None = None
    gpu_unified_bytes: int | None = None
    vram_used_bytes: int | None = None
    vram_total_bytes: int | None = None
    gpu_temp_c: float | None = None
    power_w: float | None = None
    pcie_gbps: float | None = None
    memory_gbps: float | None = None
    cpu_pct: float | None = None
    disk_pct: float | None = None
    disk_read_bytes_per_second: float | None = None
    disk_write_bytes_per_second: float | None = None
    system_ram_used_bytes: int | None = None
    system_ram_total_bytes: int | None = None
    recent_requests: tuple[RecentRequest, ...] = ()

    @classmethod
    def from_summary(cls, payload: dict) -> MonitorSample:
        timestamp = _number(payload.get("sampled_at"))
        if timestamp is None or timestamp > _MAX_TIMESTAMP:
            raise ValueError("sample timestamp is invalid")
        values = {
            field.name: (_label if field.name in _LABEL_FIELDS else _number)(
                payload.get(field.name)
            )
            for field in fields(cls)
            if field.name != "recent_requests"
        }
        rows = payload.get("recent_requests")
        recent = tuple(filter(None, (
            RecentRequest.from_row(row) for row in rows[:24]
        ))) if isinstance(rows, list) else ()
        return cls(**values, recent_requests=recent)

    def export(self) -> dict:
        summary = asdict(self)
        for row in summary["recent_requests"]:
            row.pop("prompt")
        return summary

    @classmethod
    def from_runtime(cls, payload: Any, *, sampled_at: float | None = None) -> MonitorSample:
        if not isinstance(payload, dict) or not {
            "model", "scheduler", "inference", "backend",
        }.intersection(payload):
            raise ValueError("response does not contain MLX-One runtime telemetry")
        inference = _section(payload, "inference")
        latest = _section(inference, "latest_completed_request") or payload
        active_request = _section(payload, "active_request")
        current = active_request or latest
        model = _section(payload, "model")
        scheduler = _section(payload, "scheduler")
        server = _section(payload, "server")
        cache = _section(payload, "cache")
        budget = _section(payload, "memory_budget")
        pressure = _section(inference, "memory_pressure")
        hardware = _section(payload, "hardware")
        return cls.from_summary({
            "sampled_at": sampled_at if sampled_at is not None else time.time(),
            "model": model.get("id"),
            "chip": payload.get("chip"),
            "mode": scheduler.get("execution_mode") or server.get("inference_mode"),
            "cache_backend": cache.get("backend") or server.get("cache_backend"),
            "pressure": pressure.get("state"),
            "active": scheduler.get("active_slots"),
            "slots": scheduler.get("parallel_slots"),
            "queued": scheduler.get("queue_depth"),
            "queue_capacity": scheduler.get("queue_capacity"),
            "completed": scheduler.get("completed_requests"),
            "cancelled": scheduler.get("cancelled_requests"),
            "failed": scheduler.get("failed_requests"),
            "decode_rate": current.get("decode_tokens_per_second"),
            "ttft_ms": latest.get("time_to_first_token_ms"),
            "token_gap_p95_ms": latest.get("model_token_gap_p95_ms"),
            "queue_ms": latest.get("queue_ms"),
            "prompt_tokens": current.get("prompt_tokens"),
            "generated_tokens": current.get("generated_tokens"),
            "generation_budget": active_request.get("max_tokens"),
            "generation_phase": active_request.get("phase"),
            "context_used": current.get("context_used"),
            "context_capacity": server.get("context_length") or model.get("context_length"),
            "memory_bytes": latest.get("memory_used_bytes"),
            "memory_peak_bytes": latest.get("memory_peak_bytes"),
            "memory_budget_bytes": budget.get("process_bytes"),
            "kv_bytes": cache.get("physical_bytes"),
            "prefix_entries": cache.get("prefix_entries"),
            "prefix_hits": cache.get("prefix_hits"),
            "prefix_misses": cache.get("prefix_misses"),
            "reused_tokens": current.get(
                "reused_prompt_tokens", current.get("cached_prompt_tokens")
            ),
            **{key: hardware.get(key) for key in _HARDWARE_FIELDS},
            "recent_requests": payload.get("recent_requests"),
        })


def endpoint_for(base_url: str) -> str:
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError as exc:
        raise ValueError("enter a valid HTTP or HTTPS server URL") from exc
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment or port == 0):
        raise ValueError(
            "enter an HTTP or HTTPS server URL without credentials or query parameters"
        )
    path = url.path.rstrip("/")
    if not path.endswith("/v1/runtime"):
        path += "/runtime" if path.endswith("/v1") else "/v1/runtime"
    return url._replace(path=path).geturl()


def fetch_sample(client: httpx.Client, endpoint: str) -> MonitorSample:
    try:
        response = client.get(endpoint, params={"compact": "true"})
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        message = {
            401: "Authentication required. Set MLX_ONE_API_KEY.",
            403: "Access denied. Check the server API key.",
            404: "Runtime endpoint unavailable. Check the MLX-One server URL.",
        }.get(status, f"Server returned HTTP {status}.")
        raise ValueError(message) from exc
    except httpx.TimeoutException as exc:
        raise ValueError("The runtime endpoint timed out. Retrying automatically.") from exc
    except httpx.ConnectError as exc:
        raise MonitorConnectionError("Cannot open a connection to the MLX-One server.") from exc
    except httpx.RequestError as exc:
        raise ValueError("The runtime connection was interrupted. Retrying automatically.") from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Runtime endpoint returned invalid JSON.") from exc
    return MonitorSample.from_runtime(payload)


def runtime_client() -> httpx.Client:
    key = os.getenv("MLX_ONE_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return httpx.Client(
        headers=headers, timeout=httpx.Timeout(5.0, connect=2.0),
        follow_redirects=False, trust_env=False,
    )


def read_capture(path: Path) -> list[MonitorSample]:
    with path.open("rb") as handle:
        contents = handle.read(_CAPTURE_LIMIT + 1)
    if len(contents) > _CAPTURE_LIMIT:
        raise ValueError("monitor capture exceeds 4 MiB")
    payload = json.loads(contents)
    if not isinstance(payload, dict) or payload.get("format") != CAPTURE_FORMAT:
        raise ValueError("file is not an MLX-One monitor capture")
    rows = payload.get("samples")
    if not isinstance(rows, list) or not 1 <= len(rows) <= HISTORY_LIMIT:
        raise ValueError(f"capture must contain 1–{HISTORY_LIMIT} samples")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("monitor capture has an invalid sample")
    return [MonitorSample.from_summary(row) for row in rows]


def write_capture(samples, destination: Path | None = None) -> Path:
    rows = [sample.export() for sample in samples]
    if not rows:
        raise ValueError("There are no samples to save.")
    path = destination or Path(f"mlx-one-monitor-{datetime.now():%Y%m%d-%H%M%S-%f}.json")
    with path.open("x", encoding="utf-8") as handle:
        json.dump({"format": CAPTURE_FORMAT, "samples": rows}, handle, indent=2)
        handle.write("\n")
    return path


@click.command("monitor", help="Watch a running MLX-One server from the terminal.")
@click.option("--url", default="http://127.0.0.1:8888", show_default=True, help="Server base URL.")
@click.option("--interval", type=click.FloatRange(0.5, 60), default=1.0, show_default=True,
              help="Seconds between telemetry samples.")
@click.option("--replay", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Open a capture without connecting to a server.")
@click.option("--baseline", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Compare with the final sample in a capture.")
@click.option("--once", is_flag=True, help="Print one telemetry sample as JSON and exit.")
def monitor_command(
    url: str, interval: float, replay: Path | None, baseline: Path | None, once: bool,
) -> None:
    try:
        samples = read_capture(replay) if replay is not None else []
        baseline_sample = read_capture(baseline)[-1] if baseline is not None else None
        endpoint = endpoint_for(url) if replay is None else None
        if once:
            if endpoint is None:
                sample = samples[-1]
            else:
                with runtime_client() as client:
                    sample = fetch_sample(client, endpoint)
            click.echo(json.dumps(sample.export(), indent=2))
            return
        if not all(click.get_text_stream(stream).isatty() for stream in ("stdin", "stdout")):
            raise ValueError("The monitor needs an interactive terminal. Use --once for JSON.")
        from mlx_one.monitor_ui import run_monitor

        run_monitor(endpoint, interval, samples, baseline_sample)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
