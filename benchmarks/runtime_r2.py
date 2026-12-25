"""Bounded offline R2 measurements using the public Engine and actor traces."""

import argparse
import hashlib
import json
import os
import platform
import random
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

BUDGET = 8 * 1024**3
OUTPUT = 64


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-gpu", action="store_true")
    args = parser.parse_args()
    if not args.execute_gpu:
        parser.error("requires --execute-gpu and approved Metal access")
    os.environ.update(HF_HUB_OFFLINE="1", MLX_ONE_NATIVE="0", MLX_ONE_G03="0")
    return args


def setup(checkpoint_path):
    import mlx.core as mx

    from mlx_one.text.loading import load_text_model

    checkpoint = json.loads(checkpoint_path.read_text())
    bundle = load_text_model(checkpoint["path"], revision=checkpoint["revision"], offline=True)
    mx.eval(bundle.model.parameters())
    return mx, bundle, dict(checkpoint=checkpoint, device=mx.device_info(),
                            macos=platform.mac_ver()[0], mlx=version("mlx"),
                            memory_budget_bytes=BUDGET)


def run(mx, engine, prompts, caps):
    from mlx_one.engine.execution_context import qualification_request

    actor = engine._actor
    events = deque(maxlen=4096)
    traces = deque(maxlen=4096)
    if actor:
        actor.set_event_sink(events.append)
        actor.set_trace_sink(traces.append)
    barrier = threading.Barrier(len(prompts))

    def request(index, prompt, cap):
        context = qualification_request.set({"request_id": str(index)})
        try:
            barrier.wait(timeout=10)
            begin = time.perf_counter()
            tokens, times = [], []
            finish = None
            for chunk in engine.stream(prompt, max_tokens=cap, temperature=0, seed=17):
                if chunk.token_id is not None:
                    tokens.append(chunk.token_id)
                    times.append(time.perf_counter())
                finish = chunk.finish_reason
            end = time.perf_counter()
            return dict(start=begin, end=end, latency_ms=(end-begin)*1000,
                        ttft_ms=(times[0]-begin)*1000, output_tokens=len(tokens),
                        token_digest=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                        decode_tokens_per_second=(len(tokens)-1)/(times[-1]-times[0])
                        if len(tokens) > 1 else None, finish=finish,
                        first_output=times[0], last_output=times[-1])
        finally:
            qualification_request.reset(context)

    mx.synchronize()
    mx.reset_peak_memory()
    try:
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            rows = [job.result() for job in [
                pool.submit(request, i, p, c)
                for i, (p, c) in enumerate(zip(prompts, caps, strict=True))]]
    finally:
        if actor:
            actor.set_event_sink(None)
            actor.set_trace_sink(None)
    mx.synchronize()
    elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    for i, row in enumerate(rows):
        own = [e for e in events if e["request_id"] == str(i)]
        selected = {e["event"]: e for e in own if e["event"] != "forward"}
        row["queue_ms"] = ((selected["admitted"]["time"] - selected["submitted"]["time"]) * 1000
                           if actor else None)
        row["committed_tokens"] = sum(e["committed_tokens"] for e in own
                                      if e["event"] == "forward") if actor else None
        row["actor_terminal"] = selected.get("terminal", {}).get("phase")
        forwards = [e["time"] for e in own if e["event"] == "forward"]
        row["max_forward_gap_ms"] = max(
            ((b-a)*1000 for a, b in zip(forwards, forwards[1:], strict=False)), default=None)
    stats = engine._cache_manager.stats()
    assert stats.active_handles == stats.reserved_bytes == 0
    summary = {phase: dict(Counter(t["batch_size"] for t in traces if t["phase"] == phase))
               for phase in ("prefill", "decode")}
    if not actor:
        summary = {"scope": "reference_dense, single-request APIs"}
    return dict(requests=rows, elapsed_s=elapsed,
                aggregate_tokens_per_second=sum(r["output_tokens"] for r in rows)/elapsed,
                mlx_peak_bytes=mx.get_peak_memory(), actual_forward_batches=summary,
                maximum_transient_reservation_bytes=max(
                    (t.get("transient_reserved_bytes", 0) for t in traces), default=0),
                decode_membership_sizes=sorted({len(t["request_ids"]) for t in traces
                                                if t["phase"] == "decode"}),
                cleanup={"active_handles": stats.active_handles,
                         "reserved_bytes": stats.reserved_bytes},
                active_overlap=min(r["last_output"] for r in rows) > max(
                    r["first_output"] for r in rows) if len(rows)>1 else None)


def main():
    args = arguments()
    from mlx_one import BatchingConfig, CacheConfig, Engine
    from mlx_one.engine.cache_errors import CacheCapacityError
    from mlx_one.engine.qualification import execution_parity
    from mlx_one.p0_engine_qualification import exact_prompt

    mx, bundle, identity = setup(args.checkpoint)
    config = CacheConfig(memory_budget_bytes=BUDGET, prefix_cache_enabled=False)
    modes = ("reference", "b1", "b2", "b4")
    engines = {mode: Engine(bundle, cache_config=config, execution_dtype="float16",
                           inference_mode="reference_dense" if mode == "reference" else
                           "experimental_dense_batch",
                           batching_config=BatchingConfig(max_sequences=int(mode[-1])
                           if mode != "reference" else 1)) for mode in modes}
    samples, blocked = [], []
    parity = {}
    try:
        def workload(mode, prompts, caps):
            slots = 1 if mode == "reference" else int(mode[-1])
            return [run(mx, engines[mode], prompts[i:i+slots], caps[i:i+slots])
                    for i in range(0, len(prompts), slots)]

        for mode in modes:
            warm_prompt = exact_prompt(bundle.tokenizer, 128)
            workload(mode, [warm_prompt]*4, [8]*4)
        rng = random.Random(17)
        for context in (128, 4096):
            caps = [OUTPUT, OUTPUT-5, OUTPUT-11, OUTPUT-17]
            prompts = [exact_prompt(bundle.tokenizer, context-i*3) + suffix
                       for i, suffix in enumerate(("\nA.", "\nB!", "\nC?", "\nD."))]
            lengths = [len(bundle.tokenizer.encode(p)) for p in prompts]
            if max(lengths)+OUTPUT > bundle.context_length:
                blocked.append({"context": context, "reason": "checkpoint context limit"})
                continue
            for repeat in range(3):
                order = list(modes)
                rng.shuffle(order)
                row = dict(context=context, prompt_tokens=lengths, output_caps=caps,
                           repeat=repeat+1, order=order, modes={})
                for mode in order:
                    try:
                        groups = workload(mode, prompts, caps)
                    except CacheCapacityError as exc:
                        blocked.append(dict(context=context, mode=mode, reason=str(exc)))
                        continue
                    requests = [r for group in groups for r in group["requests"]]
                    row["modes"][mode] = dict(groups=groups,
                        aggregate_tokens_per_second=sum(r["output_tokens"] for r in requests) /
                        sum(group["elapsed_s"] for group in groups),
                        peak_mlx_bytes=max(g["mlx_peak_bytes"] for g in groups))
                reference = row["modes"].get("reference")
                for mode in row["modes"].values():
                    mode["greedy_matches_reference"] = ([
                        a["token_digest"] == b["token_digest"]
                        for a, b in zip((r for g in mode["groups"] for r in g["requests"]),
                                        (r for g in reference["groups"] for r in g["requests"]),
                                        strict=True)] if reference else None)
                samples.append(row)
                print(context, repeat+1, {k: round(v["aggregate_tokens_per_second"], 2)
                                          for k,v in row["modes"].items()}, flush=True)
        for size in (1, 2, 4):
            result = engines[f"b{size}"]._device.call(
                id(bundle), lambda size=size: execution_parity(
                    bundle, mode="experimental_dense_batch",
                    prompt=exact_prompt(bundle.tokenizer, 128),
                    batch_size=size, count=3, chunk_size=512))
            parity[str(size)] = {k: result[k] for k in (
                "status", "max_error", "greedy_agreement_fraction", "comparisons",
                "component_comparisons", "prefix_restoration", "atol", "rtol")}
    finally:
        for engine in engines.values():
            engine.close()
    args.output.write_text(json.dumps(dict(**identity, samples=samples, parity=parity,
        blocked_workloads=blocked, source="d1a91ed plus working tree",
        warmups_per_mode=1, repeats=3, production_enabled=False), indent=2)+"\n")


if __name__ == "__main__":
    main()
