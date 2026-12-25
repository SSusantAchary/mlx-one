"""Greedy external-draft control of existing local Qwen2.5 base checkpoints."""

import argparse
import hashlib
import json
import os
import platform
import random
import threading
import time
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from runtime_r2 import BUDGET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-gpu", action="store_true")
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    if not args.execute_gpu:
        parser.error("requires --execute-gpu and approved Metal access")
    os.environ.update(HF_HUB_OFFLINE="1", MLX_ONE_NATIVE="0", MLX_ONE_G03="0")
    import mlx.core as mx

    from mlx_one import CacheConfig, Engine
    from mlx_one.engine import speculation as spec
    from mlx_one.engine.cache_errors import CacheCapacityError
    from mlx_one.engine.modes import configure_execution_dtype
    from mlx_one.engine.observation import observe_request
    from mlx_one.engine.timing import RequestTiming
    from mlx_one.engine.transactions import component_tensors
    from mlx_one.p0_engine_qualification import atomic_json, exact_prompt
    from mlx_one.text.loading import load_text_model

    def load(path):
        revision = path.parent.name
        bundle = load_text_model(path, revision=revision, offline=True)
        configure_execution_dtype(bundle, "float16")
        return bundle

    target, draft = map(load, (args.target, args.draft))
    spec.validate_external(target, draft, temperature=0)
    budget = CacheConfig(memory_budget_bytes=BUDGET, prefix_cache_enabled=False)
    ref = Engine(target, inference_mode="reference_dense", cache_config=budget)
    speculative = Engine(target, inference_mode="reference_dense", cache_config=budget,
                         draft_model=draft, spec_type="draft-model", spec_draft_n_max=3)
    record = dict(source="d1a91ed plus working tree", mlx=version("mlx"),
                  device=mx.device_info(), macos=platform.mac_ver()[0],
                  target={"path": str(args.target), "revision": target.revision},
                  draft={"path": str(args.draft), "revision": draft.revision},
                  tokenizer_semantics=spec.tokenizer_semantics(target),
                  eos_ids=list(target.eos_token_ids), execution_dtype="float16",
                  memory_budget_bytes=BUDGET, draft_limit=3, output_cap=96,
                  warmup_per_route=1, planned_repeats=3, samples=[],
                  blocked_workloads=[], native_mtp="BLOCKED: no local complete Qwen3.5 predictor",
                  production_enabled=False)
    prepare, accept = spec.prepare_external, spec.accept_verification
    commit, forward = spec.SpeculativeProposal.commit, spec.SpeculativeProposal._forward
    counters = Counter()
    rollback = {}

    def timed_prepare(proposal, *a, **kw):
        started = time.perf_counter()
        ids = prepare(proposal, *a, **kw)
        counters["draft_prepare_ms"] += (time.perf_counter()-started)*1000
        counters["drafted"] += proposal.drafted
        return ids

    def counted_accept(proposal, *a, **kw):
        accept(proposal, *a, **kw)
        counters["accepted"] += proposal.accepted
        counters["verification_batches"] += 1

    def checked_commit(proposal, consumed):
        before = proposal.cache[0].offset
        commit(proposal, consumed)
        if not proposal.cancelled():
            assert {c.offset for c in proposal.cache} == {before + max(consumed-1, 0)}
            counters["verified_positions"] += 1
            if consumed > 1 and tuple(proposal.candidates[:consumed-1]) == proposal.verify_ids:
                counters["direct_verified_commits"] += 1
            elif args.controls_only and consumed > 1 and not rollback:
                ids = tuple(proposal.candidates[:consumed-1])
                reference = proposal.before.clone()
                try:
                    out = target.model(mx.array([ids]), cache=reference.entries)
                    mx.eval(out.logits)
                    position = before + len(ids)
                    tensors = [(a, b) for actual, expected in zip(
                        proposal.cache, reference.entries, strict=True)
                        for a, b in zip(component_tensors(actual), component_tensors(expected),
                                        strict=True)]
                    assert tensors and all(bool(mx.array_equal(
                        a[:, :, :position], b[:, :, :position]).item()) for a, b in tensors)
                    rollback.update(position=position, tensors=len(tensors), bit_identical=True)
                finally:
                    reference.release()

    def counted_forward(proposal, ids, cache, kind):
        result = forward(proposal, ids, cache, kind)
        counters[kind] += 1
        return result

    def measure(engine, prompt, cap, cancel_after_first=False):
        counters.clear()
        cancel = threading.Event()
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()
        ids, times = [], []
        finish = None
        terminal_token = None
        timing = RequestTiming(start)
        observer = (observe_request(timing.observe)
                    if args.controls_only and engine._actor is None else nullcontext())
        with observer:
            stream = engine.stream(prompt, temperature=0, seed=17, max_tokens=cap, cancel=cancel)
            for chunk in stream:
                finish = chunk.finish_reason
                if chunk.terminal_token_id is not None:
                    terminal_token = chunk.terminal_token_id
                if chunk.token_id is not None:
                    ids.append(chunk.token_id)
                    times.append(time.perf_counter())
                    if cancel_after_first:
                        cancel.set()
        mx.synchronize()
        elapsed = time.perf_counter()-start
        stats = engine._cache_manager.stats()
        assert stats.active_handles == stats.reserved_bytes == stats.physical_bytes == 0
        traces = list(engine._actor._traces) if engine._actor else []
        verifications = [x for x in traces if x.get("staged_verification_rows")]
        return dict(
            generated=len(ids), digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            terminal_reason=finish, terminal_token=terminal_token,
            ttft_ms=(times[0]-start)*1000 if times else None,
            elapsed_s=elapsed, end_to_end_tokens_per_second=len(ids)/elapsed,
            decode_tokens_per_second=(len(ids)-1)/(times[-1]-times[0])
            if len(times)>1 else None, mlx_peak_bytes=mx.get_peak_memory(),
            metrics=dict(counters),
            acceptance_rate=counters["accepted"]/counters["drafted"]
            if counters["drafted"] else None,
            scheduled_verification_batches=len(verifications),
            verification_ms=sum(t["duration_ms"] for t in verifications),
            target_forward_calls=(len(traces) + counters["rollback-replay"]
                                  if engine._actor else timing.forwards or None),
            cleanup=True)

    try:
        with (patch.object(spec, "prepare_external", timed_prepare),
              patch.object(spec, "accept_verification", counted_accept),
              patch.object(spec.SpeculativeProposal, "commit", checked_commit),
              patch.object(spec.SpeculativeProposal, "_forward", counted_forward)):
            prompt = exact_prompt(target.tokenizer, 128)
            if args.controls_only:
                measured = [measure(engine, prompt, 8) for engine in (ref, speculative)]
                assert rollback
                exact = measured[0]["digest"] == measured[1]["digest"]
                first = next(c.token_id for c in list(ref.stream(
                    prompt, max_tokens=1, temperature=0)) if c.token_id is not None)
                stop = target.tokenizer.decode([first])
                assert target.tokenizer.encode(stop) == [first]
                for engine in (ref, speculative):
                    chunks = list(engine.stream(prompt, max_tokens=8, temperature=0,
                                                stop=(stop,)))
                    assert chunks[-1].finish_reason == "stop"
                    assert all(c.token_id is None for c in chunks)
                    stats = engine._cache_manager.stats()
                    assert stats.active_handles == stats.reserved_bytes == stats.physical_bytes == 0
                atomic_json(args.output, dict(rollback=rollback, real_stop_boundary=True,
                    exact_greedy=exact, cleanup=True,
                    target_forward_calls=[r["target_forward_calls"] for r in measured]))
                return
            measure(ref, prompt, 8)
            measure(speculative, prompt, 8)
            speculative._actor._traces.clear()
            record["cancellation"] = measure(speculative, prompt, 16, cancel_after_first=True)
            assert record["cancellation"]["terminal_reason"] == "stop"
            atomic_json(args.output, record)
            rng = random.Random(17)
            for context in (128, 4096):
                if context + record["output_cap"] > min(target.context_length,
                                                        draft.context_length):
                    record["blocked_workloads"].append(dict(context=context, reason="context"))
                    continue
                prompt = "The history of local computing. " * (context+1)
                prompt = target.tokenizer.decode(target.tokenizer.encode(prompt)[:context])
                assert len(target.tokenizer.encode(prompt)) == context
                for i in range(3):
                    routes = [("target", ref), ("external", speculative)]
                    rng.shuffle(routes)
                    results = {}
                    for key, engine in routes:
                        if engine._actor:
                            engine._actor._traces.clear()
                        try:
                            results[key] = measure(engine, prompt, record["output_cap"])
                        except CacheCapacityError as exc:
                            record["blocked_workloads"].append(
                                dict(context=context, route=key, reason=str(exc)))
                            break
                    if len(results) != 2:
                        atomic_json(args.output, record)
                        break
                    exact = all(results["target"][k] == results["external"][k]
                                for k in ("digest", "terminal_reason", "terminal_token"))
                    record["samples"].append(dict(context=context, repeat=i+1,
                        routes=results, greedy_and_terminal_match=exact))
                    atomic_json(args.output, record)
                    print(context, i+1, "exact", exact, {k: round(v["decode_tokens_per_second"], 2)
                          if v["decode_tokens_per_second"] else None for k,v in results.items()},
                          flush=True)
    finally:
        ref.close()
        speculative.close()
    record["external_numerical_status"] = "diagnostic; greedy equality recorded separately"
    atomic_json(args.output, record)


if __name__ == "__main__":
    main()
