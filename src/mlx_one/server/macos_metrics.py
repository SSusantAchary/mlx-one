"""Read host hardware counters for the monitor without elevating privileges."""

from __future__ import annotations

import os
import re
import subprocess
import time

from mlx_one.server.ioreport import IOReportSampler
from mlx_one.server.smc import gpu_temperature


def _query(*command: str) -> str:
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=0.5)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.decode(errors="replace")


def _counter(text: str, key: str) -> int | None:
    match = re.search(rf'"{re.escape(key)}"\s*=\s*(0x[\da-fA-F]+|\d+)\b', text)
    if match is None:
        return None
    value = match[1]
    return int(value, 16 if value.startswith("0x") else 10)


def _memory() -> tuple[int | None, int | None]:
    try:
        capacity = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        capacity = 0
    vm = _query("/usr/bin/vm_stat")
    page_size = re.search(r"page size of (\d+) bytes", vm)
    counts = dict(re.findall(r"^([^:\n]+):\s*(\d+)\.", vm, re.MULTILINE))
    fields = ("Pages active", "Pages wired down", "Pages occupied by compressor")
    used = (int(page_size[1]) * sum(int(counts[key]) for key in fields)
            if page_size and all(key in counts for key in fields) else None)
    return used, capacity if capacity > 0 else None


def _disk_counters() -> dict[str, tuple[int, int]]:
    output = _query("/usr/sbin/ioreg", "-r", "-c", "IOBlockStorageDriver", "-d", "1", "-w", "0")
    disks = {}
    for node in output.split("+-o "):
        device = re.search(r"\bid (0x[0-9a-fA-F]+),", node)
        stats = re.search(r'"Statistics"\s*=\s*\{([^}]+)\}', node)
        if device is not None and stats is not None:
            read = _counter(stats[1], "Bytes (Read)")
            written = _counter(stats[1], "Bytes (Write)")
            if read is not None and written is not None:
                disks[device[1]] = (read, written)
    return disks


class MacHardware:
    def __init__(self) -> None:
        self._disks: dict[str, tuple[int, int]] = {}
        self._disk_time = 0.0
        self._temp_time = float("-inf")
        self._temperature: float | None = None
        self._ioreport = IOReportSampler()

    def sample(self) -> dict:
        gpu = _query("/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-w", "0")
        model = re.search(r'^\s*"model"\s*=\s*"([^"]+)"', gpu, re.MULTILINE)
        load = _counter(gpu, "Device Utilization %")
        ram_used, ram_total = _memory()
        disks = _disk_counters()
        now = time.monotonic()
        elapsed = now - self._disk_time
        reads, writes = [], []
        for device, (read, written) in disks.items():
            if device in self._disks and elapsed > 0:
                previous_read, previous_written = self._disks[device]
                if read >= previous_read and written >= previous_written:
                    reads.append(read - previous_read)
                    writes.append(written - previous_written)
        self._disk_time, self._disks = now, disks
        if now - self._temp_time >= 5:
            self._temperature = gpu_temperature()
            self._temp_time = now
        return {
            "gpu_name": model[1] if model else None,
            "gpu_cores": _counter(gpu, "gpu-core-count"),
            "gpu_load_pct": load if load is not None and load <= 100 else None,
            "gpu_unified_bytes": _counter(gpu, "Alloc system memory"),
            "gpu_temp_c": self._temperature,
            "system_ram_used_bytes": ram_used,
            "system_ram_total_bytes": ram_total,
            "disk_read_bytes_per_second": sum(reads) / elapsed if reads else None,
            "disk_write_bytes_per_second": sum(writes) / elapsed if writes else None,
            **self._ioreport.sample(),
        }
