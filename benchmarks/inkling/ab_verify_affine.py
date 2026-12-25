"""Interleaved A/B of the Inkling verifier's packed projection in one loaded model.

The 2K/1K harness reloads the model and runs one mode per process, so machine
load and thermal drift move both the control stage and the candidate. This
script loads the checkpoint once and alternates ``panel`` and ``rowwise`` on the
same prompt, cache geometry, DSpark depth, and verifier. The B1 ``ordinary``
stage is a control: it does not call the packed panel projection, so a stable
control across modes means the paired decode difference is the projection.

Run from the repository root:

    .venv/bin/python benchmarks/inkling/ab_verify_affine.py
    .venv/bin/python benchmarks/inkling/ab_verify_affine.py --output 1024 \\
        --sequence panel rowwise rowwise panel
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "inkling"))

import run_32k_8k as bench  # noqa: E402

PACK = bench.PACK
SEED = bench.SEED


def _load_prompt(prompt_tokens):
    payload = json.loads((ROOT / "local" / "inkling-64k-4k" / "prompt.json").read_text())
    ids = payload["ids"]
    return [*ids[: prompt_tokens - 64], *ids[-64:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=int, default=2048)
    parser.add_argument("--output", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--sequence", nargs="+", default=["panel", "rowwise", "rowwise", "panel"])
    parser.add_argument("--json", type=Path,
                        default=ROOT / "local" / "inkling-64k-4k" / "ab-verify-affine.json")
    args = parser.parse_args()

    import mlx.core as mx

    from mlx_one.engine.device_executor import device_iterator
    from mlx_one.server.generation_engine import GenerationEngine
    from mlx_one.server.model_manager import ModelManager
    from mlx_one.text.generation import _stream_bundle
    from mlx_one.text.schemas import TextGenerationOptions

    ids = _load_prompt(args.prompt)
    context = args.prompt + args.output
    # Match the `panel --short` harness so the only difference is the projection.
    for flag, value in (
        ("LONG_ATTN", "1"), ("FUSED_CONV", "1"), ("FLASH_PROMPT", "0"),
        ("VERIFY_PANEL", "1"), ("CONTINUOUS_DSPARK", "0"), ("PREFILL_OVERLAP", "0"),
        ("GROUPED_EXPERTS", "0"), ("PROJECTION_BANK", "0"), ("WINDOW_PANEL", "0"),
        ("PREFILL_GROUP_512", "0"), ("METAL_REPLAY", ""),
    ):
        os.environ["MLX_ONE_INKLING_" + flag] = value
    manager = ModelManager(alias="inkling-2-mini", context_length=context)
    engine = None
    try:
        bundle = manager.load(PACK, offline=True)
        engine = GenerationEngine(manager, inference_mode="reference_dense",
                                  prefix_cache_bytes=0, cache_type_k="bf16",
                                  cache_type_v="bf16")
        dev = manager._pool.executor
        runtime = engine._cache_manager_for(bundle)
        runtime.harness_only = True
        results = []
        for index, mode in enumerate(args.sequence):
            os.environ["MLX_ONE_INKLING_VERIFY_AFFINE"] = mode
            handle = runtime.create_handle(f"ab-{index}", key_type="bf16", value_type="bf16")
            handle.metadata["inkling_speculation"] = True
            estimate = runtime.estimate_growth(
                handle, prompt_tokens=len(ids), max_new_tokens=args.output)
            runtime.reserve(handle, tokens=len(ids) + args.output, requested_bytes=estimate)
            mx.reset_peak_memory()
            measure = bench.Measure(f"ab-{mode}-{index}", f"DSpark depth {args.depth}",
                                    mx, ids, 0.0)
            draft_stats = {}
            stages = {}

            def observe(event, stages=stages, measure=measure):
                if event["kind"] == "forward" and event["phase"] == "decode":
                    stage = event.get("speculative_stage", "ordinary")
                    timing = stages.setdefault(stage, {"calls": 0, "total_ms": 0.0})
                    timing["calls"] += 1
                    timing["total_ms"] += event["duration_ms"]
                    measure.forward_times.append(event["at"])
                elif event["kind"] == "token":
                    measure.output([event["token_id"]], at=event["at"])

            stream = device_iterator(dev, str(PACK), _stream_bundle(
                bundle, "", TextGenerationOptions(
                    max_tokens=args.output, temperature=0.0, seed=SEED),
                lambda measure=measure: not measure.memory_safe(), context_length=context,
                cache=handle.bundle.entries, cache_type_k="bf16", cache_type_v="bf16",
                on_execution=observe, _cache_runtime=runtime, _cache_handle=handle,
                _prepared_input_ids=tuple(ids), spec_type="draft-mtp",
                spec_draft_n_max=args.depth, speculative_stats=draft_stats,
                _ignore_eos=True, _token_events_only=True,
            ))
            try:
                for _ in stream:
                    pass
            finally:
                stream.close()
                dev.call(str(PACK), lambda handle=handle: runtime.release(handle))
            record = {
                "mode": mode,
                "index": index,
                "decode_tokens_per_second": measure.rate(measure.times),
                "ttft_seconds": measure.times[0] - measure.start if measure.times else None,
                "generated_tokens": len(measure.tokens),
                "output_sha256": bench.digest(measure.tokens) if measure.tokens else None,
                "peak_mlx_bytes": mx.get_peak_memory(),
                "stages": stages,
                **measure.latency(),
                **draft_stats,
            }
            results.append(record)
            print(f"{mode:8s} run {index}  decode {record['decode_tokens_per_second']:6.2f} tok/s  "
                  f"ordinary {stages.get('ordinary', {}).get('total_ms', 0) / 1000:6.1f}s  "
                  f"verify-panel {stages.get('verify-panel', {}).get('total_ms', 0) / 1000:6.1f}s  "
                  f"ids {record['output_sha256'][:12]}", flush=True)

        report = {
            "device": mx.device_info(),
            "mlx_version": mx.__version__,
            "prompt_tokens": len(ids),
            "output_tokens": args.output,
            "depth": args.depth,
            "sequence": args.sequence,
            "results": results,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.json}", flush=True)
    finally:
        if engine:
            engine.close()
        manager.unload()


if __name__ == "__main__":
    main()
