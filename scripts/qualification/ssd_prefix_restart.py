#!/usr/bin/env python3
"""Real-checkpoint SSD prefix reuse across cache-manager recreation.

Populates the persistent prefix tier with a real Qwen2.5 checkpoint, closes the
cache manager, and creates another in the same process against the same
directory. Measures restore latency and checks isolation between explicit
cache namespaces. Writes a JSON receipt to ``--output``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx

from mlx_one.engine.cache_manager import CacheManager
from mlx_one.engine.cache_specs import CacheConfig
from mlx_one.text import load_text_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--revision", default="060db6499f32faf8b98477b0a26969ef7d8b9987")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--budget-bytes", type=int, default=64 * 1024 * 1024)
    return parser.parse_args()


def config(directory: Path, budget: int) -> CacheConfig:
    return CacheConfig(
        ssd_cache_directory=str(directory),
        ssd_cache_budget_bytes=budget,
        ssd_staging_budget_bytes=budget,
    )


def populate(manager: CacheManager, tokens: tuple[int, ...]) -> None:
    handle = manager.create_handle("donor")
    try:
        output = manager.bundle.model(mx.array([tokens]), cache=handle.bundle.entries)
        mx.eval(output.logits)
        fingerprint = manager.fingerprint(namespace="alice")
        published = manager.publish_prefix(handle, fingerprint, tokens)
        if not published:
            raise SystemExit("prefix publication failed")
    finally:
        manager.release(handle)


def main() -> None:
    args = parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    bundle = load_text_model(args.model, revision=args.revision, offline=True)
    tokens = tuple(bundle.tokenizer.encode("The quick brown fox " * 32))[: args.tokens]

    first = CacheManager(bundle, config(args.directory, args.budget_bytes))
    try:
        populate(first, tokens)
        stored = first.cold_prefix.stats()
    finally:
        first.close()

    restarted = CacheManager(bundle, config(args.directory, args.budget_bytes))
    try:
        fingerprint = restarted.fingerprint(namespace="alice")
        borrower = restarted.create_handle("borrower")
        try:
            started = time.perf_counter()
            reused = restarted.adopt_prefix(borrower, fingerprint, tokens)
            restore_ms = (time.perf_counter() - started) * 1000
            tier = borrower.metadata.get("prefix_storage_tier")
        finally:
            restarted.release(borrower)

        other = restarted.fingerprint(namespace="bob")
        isolated = restarted.create_handle("isolated")
        try:
            isolated_reuse = restarted.adopt_prefix(isolated, other, tokens)
        finally:
            restarted.release(isolated)
        hits = restarted.cold_prefix.stats()
    finally:
        restarted.close()

    receipt = {
        "model": args.model,
        "revision": args.revision,
        "tokens": len(tokens),
        "stored_entries": stored["entries"],
        "stored_disk_bytes": stored["disk_bytes"],
        "reused_tokens": reused,
        "restore_latency_ms": restore_ms,
        "storage_tier": tier,
        "restart_hits": hits["hits"],
        "restart_misses": hits["misses"],
        "client_isolation_reuse": isolated_reuse,
        "passed": bool(reused > 0 and tier == "ssd" and isolated_reuse == 0
                       and hits["hits"] >= 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True))
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
