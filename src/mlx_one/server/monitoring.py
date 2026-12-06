"""Bounded request and hardware samples for compact monitoring."""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import time
from collections import deque
from itertools import islice

from mlx_one.engine.execution_context import RequestTimeoutError
from mlx_one.server.macos_metrics import MacHardware


class ServerMonitor:
    def __init__(self) -> None:
        self.requests = deque(maxlen=64)
        self._active = {}
        self._cpu_sample = (time.monotonic(), time.process_time())
        self._cpu_percent = None
        self._mac = MacHardware() if sys.platform == "darwin" else None
        self._hardware_read_at = float("-inf")
        self._hardware_sample = {}
        self._hardware_lock = asyncio.Lock()

    async def hardware(self) -> dict:
        """Report hardware metrics on the host running the model."""
        now, cpu = time.monotonic(), time.process_time()
        previous_at, previous_cpu = self._cpu_sample
        elapsed = now - previous_at
        if elapsed >= 0.25:
            cores = os.cpu_count() or 1
            self._cpu_percent = min(100.0, 100 * (cpu - previous_cpu) / (elapsed * cores))
            self._cpu_sample = (now, cpu)
        try:
            disk = shutil.disk_usage(".")
            disk_percent = 100 * disk.used / disk.total if disk.total else None
        except OSError:
            disk_percent = None
        if (self._mac is not None and not self._hardware_lock.locked()
                and now - self._hardware_read_at >= 1.0):
            async with self._hardware_lock:
                self._hardware_sample = await asyncio.to_thread(self._mac.sample)
                self._hardware_read_at = time.monotonic()
        return {"cpu_pct": self._cpu_percent, "disk_pct": disk_percent, **self._hardware_sample}

    def recent(self, principal: str | None) -> list[dict]:
        matching = (row for key, row in reversed(self.requests) if key == principal)
        return list(islice(matching, 24))

    def active(self, principal: str | None) -> dict | None:
        return next((row for key, row in self._active.values() if key == principal), None)

    async def observe(self, stream, principal: str | None, prompt: str, max_tokens: int):
        started = time.monotonic()
        request_id = object()
        status = None
        metrics = {}
        try:
            async for event in stream:
                progress = getattr(event, "progress", None)
                if progress and "generated_tokens" in progress and event.finish_reason is None:
                    live = {key: progress.get(key) for key in (
                        "generated_tokens", "phase", "decode_tokens_per_second",
                        "prompt_tokens", "reused_prompt_tokens", "context_used",
                    )}
                    self._active[request_id] = (principal, {**live, "max_tokens": max_tokens})
                if event.metrics is not None:
                    metrics = event.metrics
                if event.finish_reason is not None:
                    self._active.pop(request_id, None)
                    status = {"cancelled": "Cancelled", "error": "Failed"}.get(
                        event.finish_reason, "Done"
                    )
                yield event
            status = status or "Failed"
        except RequestTimeoutError:
            status = "Timed out"
            raise
        except Exception:
            status = "Failed"
            raise
        finally:
            self._active.pop(request_id, None)
            # Prompt previews are available only to the request's authenticated principal.
            preview = " ".join(prompt[:98].split()) if principal is not None else None
            if preview and len(prompt) > 98:
                preview = preview.rstrip() + "…"
            self.requests.append((principal, {
                "finished_at": time.time(),
                "status": status or "Cancelled",
                "prompt": preview,
                "prompt_tokens": metrics.get("prompt_tokens"),
                "reused_tokens": metrics.get("reused_prompt_tokens"),
                "generated_tokens": metrics.get("generated_tokens"),
                "decode_rate": metrics.get("decode_tokens_per_second"),
                "duration_ms": (time.monotonic() - started) * 1000,
            }))
            await stream.aclose()
