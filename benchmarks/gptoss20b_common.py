"""Evidence helpers for serial, cold-prefix GPT-OSS hardware experiments."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import resource
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (
        position - lower
    )


def thermal_state():
    result = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True)
    return {
        "source": "pmset -g therm",
        "text": result.stdout.strip(),
        "returncode": result.returncode,
        "stderr": result.stderr.strip(),
        "temperature_celsius": None,
        "power_watts": None,
    }


def environment(mx):
    info = json.loads(subprocess.check_output(["system_profiler", "-json", "SPHardwareDataType"]))
    hardware = info["SPHardwareDataType"][0]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runner_files": {
            str(p.relative_to(ROOT)): digest(p)
            for p in sorted((ROOT / "benchmarks").glob("gptoss20b_*.py"))
        },
        "python": platform.python_version(),
        "macos": platform.mac_ver()[0],
        "mlx": importlib.metadata.version("mlx"),
        "mlx_metal": importlib.metadata.version("mlx-metal"),
        "hardware": {
            key: hardware.get(key)
            for key in ("machine_name", "machine_model", "chip_type", "physical_memory")
        },
        "device": mx.device_info(),
        "source_commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "source_files": {
            str(p.relative_to(ROOT)): digest(p)
            for p in sorted((ROOT / "src/mlx_one").rglob("*.py"))
        },
        "thermal": thermal_state(),
    }


def checkpoint_identity(path, repo_id, revision, hub_metadata=None):
    path = Path(path).expanduser().resolve()
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
        for p in sorted(path.iterdir())
        if p.is_file() and not p.name.startswith(".")
    }
    remote = json.loads(Path(hub_metadata).read_text()) if hub_metadata else None
    if remote:
        if remote["sha"] != revision or remote["id"] != repo_id:
            raise ValueError("Pinned checkpoint identity differs from Hub metadata")
        siblings = {row["rfilename"]: row for row in remote["siblings"]}
        for name, row in files.items():
            expected = siblings.get(name, {})
            if "lfs" in expected:
                if row["sha256"] != expected["lfs"]["sha256"]:
                    raise ValueError(f"Pinned checkpoint bytes differ: {name}")
            elif expected.get("blobId"):
                raw = (path / name).read_bytes()
                git_hash = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                if git_hash != expected["blobId"]:
                    raise ValueError(f"Pinned checkpoint metadata differs: {name}")
            else:
                raise ValueError(f"Unpinned checkpoint file: {name}")
    config = json.loads((path / "config.json").read_text())
    quant = config.get("quantization_config", config.get("quantization", {}))
    return {
        "repo_id": repo_id,
        "revision": revision,
        "files": files,
        "hub_bytes_verified": remote is not None,
        "architecture": {
            key: value
            for key, value in config.items()
            if key not in {"quantization", "quantization_config"}
        },
        "quantization": quant,
        "local_assets": "Existing user checkpoint, read-only; not downloaded or removed",
    }


def prompt_components(tokenizer):
    """Shared prefix/filler/suffix for exact-length controlled workloads."""
    prefix = tokenizer.encode(
        "<|start|>system<|message|>You are a careful technical teacher.<|end|>"
        "<|start|>user<|message|>",
        add_special_tokens=False,
    )
    suffix = tokenizer.encode(
        "\nWrite a detailed tutorial with one hundred numbered worked examples "
        "of linear algebra. Explain every intermediate step and keep going "
        "until every example is complete.<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>",
        add_special_tokens=False,
    )
    filler = tokenizer.encode(
        "Here is background material about vectors, matrices, geometry, "
        "probability and numerical computation. ",
        add_special_tokens=False,
    )
    return prefix, filler, suffix


def prompt_ids(tokenizer, length):
    """Construct an exact-length synthetic workload with an intact Harmony suffix."""
    prefix, filler, suffix = prompt_components(tokenizer)
    count = length - len(prefix) - len(suffix)
    if count < 0:
        raise ValueError("Prompt length cannot retain the complete task and Harmony suffix")
    return prefix + (filler * ((count + len(filler) - 1) // len(filler)))[:count] + suffix


def memory(mx):
    return {
        "active_bytes": mx.get_active_memory(),
        "cache_bytes": mx.get_cache_memory(),
        "peak_active_bytes": mx.get_peak_memory(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_allocated_bytes": None,
        ("peak_allocated_note"): (
            "MLX exposes peak active, but not peak active-plus-cache in this API"
        ),
    }


def swap_usage():
    """Parse ``sysctl vm.swapusage`` into bytes for a per-run swap delta."""
    import re

    result = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True)
    text = result.stdout.strip()
    values = {}
    for key, value, unit in re.findall(r"(\w+)\s*=\s*([\d.]+)([MG])", text):
        values[key] = float(value) * (1024**3 if unit == "G" else 1024**2)
    return {
        "text": text,
        "total_bytes": values.get("total"),
        "used_bytes": values.get("used"),
        "free_bytes": values.get("free"),
        "returncode": result.returncode,
    }


def memory_pressure():
    result = subprocess.run(["memory_pressure"], capture_output=True, text=True)
    return {"text": result.stdout.strip(), "returncode": result.returncode}


def vm_stat():
    result = subprocess.run(["vm_stat"], capture_output=True, text=True)
    return {"text": result.stdout.strip(), "returncode": result.returncode}


def prefill_ranges(length, chunk_size, *, leave_last=False):
    start = 0
    while start < length:
        remaining = length - start
        width = min(chunk_size, remaining - 1 if leave_last and remaining > 1 else remaining)
        yield start, start + width
        start += width


def timed_direct(
    model, ids, budget, mx, *, chunk_size=512, eos_ids=(), mlx_lm=False, leave_last=False
):
    if not mlx_lm and len(ids) + budget > model.config.max_position_embeddings:
        raise ValueError(
            "Prompt plus output exceeds the configured context; truncation is forbidden"
        )
    if mlx_lm:
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(model)
    else:
        cache = model.make_cache()
    mx.reset_peak_memory()
    swap_before = swap_usage()
    started = time.perf_counter()
    for offset, end in prefill_ranges(len(ids), chunk_size, leave_last=leave_last):
        tokens = mx.array([ids[offset:end]], dtype=mx.int32)
        if mlx_lm:
            output = model(tokens, cache=cache)
            logits = output[:, -1:, :]
        else:
            output = model(
                tokens, cache=cache, logits_mode="last_only" if end == len(ids) else "no_logits"
            )
            logits = output.logits
        state = [
            value
            for entry in cache
            for value in (entry.state() if callable(getattr(entry, "state", None)) else entry.state)
            if value is not None
        ]
        mx.eval(state, output.last_hidden_state if not mlx_lm else output)
        if leave_last and end < len(ids):
            mx.clear_cache()
    prefill_finished = time.perf_counter()
    selected = mx.argmax(logits[0, -1, :], axis=-1)
    mx.eval(selected)
    generated = [int(selected.item())]
    first_finished = time.perf_counter()
    timings = []
    host_submission = sampling_submission = scalar_extraction = 0.0
    decode_started = time.perf_counter()
    while len(generated) < budget and generated[-1] not in eos_ids:
        start = time.perf_counter()
        token = selected.reshape(1, 1)
        output = (
            model(token, cache=cache)
            if mlx_lm
            else model(token, cache=cache, logits_mode="last_only")
        )
        logits = output if mlx_lm else output.logits
        submitted = time.perf_counter()
        selected = mx.argmax(logits[0, -1, :], axis=-1)
        sampled = time.perf_counter()
        mx.eval(selected)
        evaluated = time.perf_counter()
        generated.append(int(selected.item()))
        ended = time.perf_counter()
        host_submission += submitted - start
        sampling_submission += sampled - submitted
        scalar_extraction += ended - evaluated
        timings.append(ended - start)
    mx.synchronize()
    decode_seconds = time.perf_counter() - decode_started
    decode_count = len(generated) - 1
    swap_after = swap_usage()
    return {
        "prompt_tokens": len(ids),
        "output_budget": budget,
        "generated_tokens": len(generated),
        "decode_tokens": decode_count,
        "token_ids": generated,
        "token_sha256": hashlib.sha256(json.dumps(generated).encode()).hexdigest(),
        "prefill_seconds": prefill_finished - started,
        "prefill_tps": len(ids) / (prefill_finished - started),
        "ttft_seconds": first_finished - started,
        "decode_seconds": decode_seconds,
        "decode_tps": decode_count / decode_seconds if decode_count else None,
        "token_p50_seconds": statistics.median(timings) if timings else None,
        "token_p95_seconds": percentile(timings, 0.95) if timings else None,
        "host_graph_submission_seconds": host_submission,
        "sampling_graph_submission_seconds": sampling_submission,
        "scalar_extraction_seconds": scalar_extraction,
        "gpu_forward_and_sampling_seconds": None,
        "timing_note": "One synchronized argmax per emitted decode token; GPU forward and sampling "
        "share the evaluation interval. First output belongs to prefill and is excluded "
        "from both decode numerator and denominator. No prefix reuse or speculation.",
        "finish_reason": "eos" if generated[-1] in eos_ids else "length",
        "peak_active_bytes": mx.get_peak_memory(),
        "memory": memory(mx),
        "swap_before": swap_before,
        "swap_after": swap_after,
        "swap_delta_bytes": (
            swap_after["used_bytes"] - swap_before["used_bytes"]
            if swap_after["used_bytes"] is not None and swap_before["used_bytes"] is not None
            else None
        ),
        "memory_pressure": memory_pressure(),
    }
