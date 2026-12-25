"""Small runtime helpers shared by native video pipelines."""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys


def host_rss_peak_bytes() -> int | None:
    """Return the process lifetime peak RSS (ru_maxrss) in bytes."""
    try:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError):
        return None
    if sys.platform == "darwin":
        return int(value)
    return int(value) * 1024


def host_rss_bytes() -> int | None:
    """Deprecated alias for host_rss_peak_bytes."""
    return host_rss_peak_bytes()


def current_rss_bytes() -> int | None:
    """Return the process current RSS in bytes when available."""
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            return int(psutil.Process().memory_info().rss)
        except Exception:
            pass
    try:
        output = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, ValueError):
        return None
    if output.returncode != 0:
        return None
    value = output.stdout.strip()
    if not value:
        return None
    try:
        return int(value) * 1024
    except ValueError:
        return None


def current_rss_source() -> str | None:
    """Return the source used by current_rss_bytes when available."""
    try:
        import psutil  # noqa: F401
    except ImportError:
        psutil = None
    if psutil is not None:
        return "psutil.Process().memory_info().rss"
    if shutil.which("ps"):
        return "ps -o rss= -p <pid> (KiB * 1024)"
    return None


def mlx_module():
    return sys.modules.get("mlx.core")


def synchronize() -> None:
    mx = mlx_module()
    if mx is not None:
        mx.synchronize()


def clear_cache() -> None:
    mx = mlx_module()
    if mx is not None:
        mx.clear_cache()


def peak_memory_bytes() -> int | None:
    mx = mlx_module()
    if mx is None:
        return None
    return int(mx.get_peak_memory())


def phase_peak_bytes(baseline_active: int | None) -> int | None:
    """Return the peak MLX bytes for a phase, including its baseline active bytes."""
    peak = peak_memory_bytes()
    if peak is None:
        return baseline_active
    if baseline_active is None:
        return peak
    return max(peak, baseline_active)


def active_memory_bytes() -> int | None:
    mx = mlx_module()
    if mx is None:
        return None
    return int(mx.get_active_memory())


def cached_memory_bytes() -> int | None:
    mx = mlx_module()
    if mx is None:
        return None
    return int(mx.get_cache_memory())


def reset_peak_memory() -> None:
    mx = mlx_module()
    if mx is not None:
        mx.reset_peak_memory()
