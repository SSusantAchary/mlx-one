"""Bounded cold-prefix write/restore probe in a dedicated temporary directory."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from runtime_r2 import BUDGET, arguments, setup

DISK = 256 * 1024**2
STAGING = 256 * 1024**2
NAMESPACE = "r4-ssd-evidence"

# A fresh interpreter loads the same checkpoint and adopts under the stable namespace.
RESTART_PROBE = """
import json, sys
from pathlib import Path
from runtime_r2 import setup
from runtime_r4 import config, NAMESPACE
from mlx_one.engine.cache_manager import CacheManager
from mlx_one.p0_engine_qualification import exact_prompt
_, bundle, _ = setup(Path(sys.argv[1]))
runtime = CacheManager(bundle, config(sys.argv[2]))
try:
    handle = runtime.create_handle('restart')
    tokens = tuple(bundle.tokenizer.encode(exact_prompt(bundle.tokenizer, 4096))) + (315,)
    fp = runtime.fingerprint(namespace=NAMESPACE)
    reused = runtime.adopt_prefix(handle, fp, tokens)
    print(json.dumps(dict(reused=reused, disk_entries=runtime.cold_prefix.stats()['entries'],
                          position=handle.bundle.offset, fingerprint=fp.digest)))
finally:
    runtime.close()
"""


def config(directory):
    from mlx_one import CacheConfig

    return CacheConfig(memory_budget_bytes=BUDGET, prefix_cache_budget_bytes=DISK,
        ssd_cache_directory=str(directory), ssd_cache_budget_bytes=DISK,
        ssd_staging_budget_bytes=STAGING)


def main():
    args = arguments()
    from mlx_one.engine.cache_manager import CacheManager
    from mlx_one.engine.parity import compare_logits
    from mlx_one.inference_baseline import TOLERANCES
    from mlx_one.ops.logits import LogitsMode
    from mlx_one.p0_engine_qualification import exact_prompt

    mx, bundle, identity = setup(args.checkpoint)
    tokens = tuple(bundle.tokenizer.encode(exact_prompt(bundle.tokenizer, 4096)))
    suffix = (315,)
    with tempfile.TemporaryDirectory(prefix="mlx-one-r4-") as directory:
        runtime = CacheManager(bundle, config(directory))
        fp = runtime.fingerprint(namespace=NAMESPACE)
        donor = runtime.create_handle("donor")
        rows = []
        try:
            for start in range(0, len(tokens), 512):
                output = bundle.model(mx.array([tokens[start:start+512]]),
                                      cache=donor.bundle.entries, logits_mode=LogitsMode.NO_LOGITS)
                mx.eval(output.last_hidden_state)
            mx.synchronize()
            mx.reset_peak_memory()
            begin = time.perf_counter()
            assert runtime._publish_cold(donor, fp, tokens)
            write_ms = (time.perf_counter()-begin)*1000
            write_peak = mx.get_peak_memory()
            disk = runtime.cold_prefix.stats()
            expected = bundle.model(mx.array([suffix]), cache=donor.bundle.entries).logits
            mx.eval(expected)
            runtime.release(donor)
            atol, rtol = TOLERANCES[str(expected.dtype).rsplit(".", 1)[-1]]
            for i in range(3):
                peer = runtime.create_handle(f"restore-{i}")
                try:
                    mx.synchronize()
                    baseline = mx.get_active_memory()
                    mx.reset_peak_memory()
                    begin = time.perf_counter()
                    reused = runtime.adopt_prefix(peer, fp, tokens+suffix)
                    mx.synchronize()
                    read_ms = (time.perf_counter()-begin)*1000
                    peak = mx.get_peak_memory()
                    active = mx.get_active_memory()
                    assert reused == len(tokens) and peer.metadata["prefix_storage_tier"] == "ssd"
                    assert peer.bundle.offset == len(tokens)
                    retained = peer.bundle.allocated_nbytes
                    output = bundle.model(mx.array([suffix]), cache=peer.bundle.entries)
                    control = compare_logits(expected, output.logits, atol=atol, rtol=rtol, mx=mx)
                    assert control["max_error"] == 0 and control["within_tolerance"]
                    rows.append(dict(repeat=i+1, restore_ms=read_ms, reused_tokens=reused,
                                     peak_mlx_bytes=peak, mlx_active_delta_bytes=active-baseline,
                                     retained_cache_bytes=retained, continuation=control))
                finally:
                    runtime.release(peer)
                stats = runtime.stats()
                assert stats.active_handles == stats.reserved_bytes == stats.physical_bytes == 0
        finally:
            runtime.close()
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent)}
        probe = subprocess.run([sys.executable, "-c", RESTART_PROBE,
            str(args.checkpoint), directory], capture_output=True, text=True,
            check=True, timeout=60, env=env)
        restart = json.loads(probe.stdout)
        assert restart["disk_entries"] == 1
        assert restart["reused"] == restart["position"] == len(tokens)
        assert restart.pop("fingerprint") != fp.digest
    args.output.write_text(json.dumps(dict(**identity, source="d1a91ed plus working tree",
        model_namespace="temporary dedicated cache", prompt_tokens=len(tokens),
        disk=disk, index_metadata_excluded_from_generation_quota=True, write_ms=write_ms,
        write_peak_mlx_bytes=write_peak, restores=rows, restart=restart, cleanup_verified=True,
        scope="manager staging, adoption and same-cached continuation; OS caching uncontrolled",
        fresh_cached_model_qualified=False, enabled_by_default=False), indent=2)+"\n")
    print("write_ms", round(write_ms, 2), "restore_ms",
          [round(row["restore_ms"], 2) for row in rows], "restart", restart, flush=True)


if __name__ == "__main__":
    main()
