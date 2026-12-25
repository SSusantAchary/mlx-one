"""One fixed-token Inkling request per backend, with shared prompt IDs and timing."""
from __future__ import annotations

import hashlib
import json
import os
import random
import signal
import sys
import time
from bisect import bisect_right
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "local" / "inkling-32k-8k"
PACK = Path.home() / ".mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed"
PROMPT, OUTPUT, CONTEXT, SEED = 32768, 8192, 65536, 17


def save(file, data):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / file
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def prepare():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(PACK / "tokenizer.json"))
    rng = random.Random(SEED)
    subjects = ["latency", "fairness", "backpressure", "admission", "routing", "availability",
                "storage", "durability", "measurement", "observability", "privacy", "recovery",
                "validation", "testing", "migration", "configuration"]
    contexts = ["regional replicas", "interactive queues", "scheduled workloads", "event ingestion",
                "operator workflows", "cache invalidation", "client retries", "service discovery",
                "partitioned datasets", "asynchronous workers", "database connections", "batch ingest"]
    verbs = ["measure", "review", "bound", "replay", "instrument", "schedule", "sample", "label",
             "gate", "simulate", "timeout", "isolate", "retry", "partition", "archive", "throttle"]
    paragraphs = []
    for number in range(2500):
        selected = rng.sample(subjects, 3)
        first, second = rng.sample(contexts, 2)
        lhs, rhs = rng.sample(verbs, 2)
        threshold = rng.randrange(2, 300)
        paragraphs.append(f"Observation {number + 1} from {first}: {selected[0]} matters when "
                          f"the headroom changes. For {second}, {lhs} {selected[1]} before "
                          f"the limit of {threshold}, then {rhs} {selected[2]}.")
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    start = encode("<|message_user|><|content_text|>Read these synthetic system design notes.\n")
    end = encode("\nWrite a thorough English handbook grounded in the notes. Cover design, "
                 "mechanics, failure handling, practical walkthroughs, metrics, and tests. "
                 "Give many detailed examples. Aim for a chapter-length answer."
                 "<|end_message|><|message_system|><|content_text|>"
                 "Thinking effort level: 0<|end_message|>")
    bodies = encode("\n".join(paragraphs))
    ids = [*start, *bodies[:PROMPT-len(start)-len(end)], *end]
    assert len(ids) == PROMPT
    save("prompt.json", {"ids": ids, "sha256": digest(ids), "prompt_tokens": PROMPT,
                         "requested_output_tokens": OUTPUT, "temperature": 0, "seed": SEED,
                         "context_cap": CONTEXT, "eos_policy": "ignore for benchmark only"})
    print("prepared", PROMPT, digest(ids), flush=True)


class Measure:
    def __init__(self, engine, spec, mx, ids, load_s):
        self.engine, self.spec, self.mx = engine, spec, mx
        self.ids, self.load_s = ids, load_s
        self.start = time.perf_counter()
        self.prefill = 0
        self.tokens = []
        self.times = []
        self.forward_times = []
        self.next_progress = 1024
        self.next_prefill = 4096
        self.last_save = 0.0
        self.error = None
        self.ceiling = min(int(mx.device_info()["memory_size"] * 0.75),
                           mx.device_info()["max_recommended_working_set_size"])

    def memory_safe(self):
        return self.mx.get_active_memory() < self.ceiling

    def prefilling(self, count):
        self.prefill = max(self.prefill, count)
        if self.prefill >= self.next_prefill:
            self.next_prefill += 4096
            print(self.engine, "prefill", self.prefill, "/", PROMPT,
                  f"{time.perf_counter() - self.start:.1f}s", flush=True)
            self.write("prefill")

    def output(self, tokens, at=None):
        if not tokens:
            return
        t = time.perf_counter() if at is None else at
        self.tokens.extend(int(token) for token in tokens)
        self.times.extend([t] * len(tokens))
        if len(self.times) == len(tokens):
            print(self.engine, "first token", f"{t - self.start:.2f}s", flush=True)
            self.write("decode")
        if len(self.times) >= self.next_progress:
            print(self.engine, "decode", len(self.times), "/", OUTPUT,
                  f"{self.rate(self.times):.2f} tok/s", flush=True)
            self.next_progress += 1024
            self.write("decode")

    @staticmethod
    def rate(samples):
        if len(samples) < 2 or samples[-1] <= samples[0]:
            return None
        return (len(samples) - 1) / (samples[-1] - samples[0])

    @staticmethod
    def p95(samples):
        if not samples:
            return None
        ordered = sorted(samples)
        index = (len(ordered) - 1) * 0.95
        lo = int(index)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)

    def latency(self):
        """Inter-token and inter-burst p95, grouping tokens by the forward that made them."""
        if len(self.times) < 2:
            return {}
        gaps = [b - a for a, b in zip(self.times, self.times[1:], strict=False)]
        forwards = self.forward_times
        bursts = []
        for t in self.times:
            index = bisect_right(forwards, t) - 1 if forwards else -1
            if bursts and bursts[-1][0] == index:
                bursts[-1][1].append(t)
            else:
                bursts.append((index, [t]))
        burst_gaps = [bursts[i + 1][1][0] - bursts[i][1][-1]
                      for i in range(len(bursts) - 1)]
        return {
            "p95_inter_token_ms": self.p95(gaps) * 1000 if gaps else None,
            "p95_burst_gap_ms": self.p95(burst_gaps) * 1000 if burst_gaps else None,
            "burst_count": len(bursts),
            "mean_burst_tokens": len(self.times) / len(bursts) if bursts else None,
        }

    def write(self, phase, **extra):
        payload = {
            "engine": self.engine, "spec": self.spec, "status": phase,
            "prompt_tokens": len(self.ids), "prompt_sha256": digest(self.ids),
            "prefill_tokens_completed": self.prefill, "generated_tokens": len(self.tokens),
            "context_at_end": len(self.ids) + len(self.tokens),
            "load_seconds": self.load_s, "elapsed_request_seconds": time.perf_counter()-self.start,
            "ttft_seconds": self.times[0]-self.start if self.times else None,
            "decode_tokens_per_second": self.rate(self.times),
            "last_1024_decode_tokens_per_second": self.rate(self.times[-1024:])
                if len(self.times) >= 1024 else None,
            "peak_mlx_bytes": self.mx.get_peak_memory(), "memory_ceiling_bytes": self.ceiling,
            "output_sha256": digest(self.tokens) if self.tokens else None,
            **extra,
        }
        payload.update(self.latency())
        rounds = extra.get("verified_panels", 0) + extra.get("fallback_rounds", 0)
        if rounds:
            payload["verification_rounds"] = rounds
            payload["accepted_draft_tokens_per_round"] = (
                extra.get("accepted_draft_tokens", 0) / rounds)
            payload["committed_tokens_per_round"] = len(self.tokens) / rounds
        save(self.engine + ".json", payload)


def reference_native_flags():
    # Pin the historical reference receipts to the same model options.
    for flag in ("FUSED_CONV", "LONG_ATTN", "VERIFY_PANEL", "CONTINUOUS_DSPARK", "PREFILL_OVERLAP"):
        os.environ["MLX_ONE_INKLING_" + flag] = "0"


def mlxf(ids, *, spec="none", depth=3):
    import mlx.core as mx

    from mlx_one.engine.device_executor import device_iterator
    from mlx_one.server.generation_engine import GenerationEngine
    from mlx_one.server.model_manager import ModelManager
    from mlx_one.text.generation import _stream_bundle
    from mlx_one.text.schemas import TextGenerationOptions

    load_started = time.perf_counter()
    manager = ModelManager(alias="inkling-2-mini", context_length=CONTEXT)
    engine = None
    try:
        bundle = manager.load(PACK, offline=True)
        engine = GenerationEngine(manager, inference_mode="reference_dense", prefix_cache_bytes=0,
                                  cache_type_k="bf16", cache_type_v="bf16")
        dev = manager._pool.executor
        def setup():
            runtime = engine._cache_manager_for(bundle)
            runtime.harness_only = True
            h = runtime.create_handle("inkling-fixed-length", key_type="bf16", value_type="bf16")
            if spec == "draft-mtp":
                h.metadata["inkling_speculation"] = True
            try:
                estimate = runtime.estimate_growth(h, prompt_tokens=len(ids), max_new_tokens=OUTPUT)
                runtime.reserve(h, tokens=len(ids)+OUTPUT, requested_bytes=estimate)
            except BaseException:
                runtime.release(h)
                raise
            mx.reset_peak_memory()
            return runtime, h, estimate

        runtime, handle, reserve = dev.call(str(PACK), setup)
        dspark = spec == "draft-mtp"
        m = Measure("mlx-one-dspark" if dspark else "mlx-one",
                    f"DSpark depth {depth}" if dspark else "reference B1",
                    mx, ids, time.perf_counter()-load_started)
        draft_stats = {}
        panel_proofs = []
        prefill_width_counts = {}
        decode_stage_timings_ms = {}
        print("mlx-one loaded", m.load_s, "reserved", reserve, flush=True)
        m.write("prefill", reserved_request_bytes=reserve)
        def observe(event):
            if event["kind"] == "forward" and event["phase"] == "prefill":
                width = event["input_tokens"]
                prefill_width_counts[width] = prefill_width_counts.get(width, 0) + 1
                m.prefilling(m.prefill + width)
            elif event["kind"] == "forward" and event["phase"] == "decode":
                stage = event.get("speculative_stage", "ordinary")
                timing = decode_stage_timings_ms.setdefault(stage, {"calls": 0, "total_ms": 0.0})
                timing["calls"] += 1
                timing["total_ms"] += event["duration_ms"]
                m.forward_times.append(event["at"])
            elif event["kind"] == "token":
                m.output([event["token_id"]], at=event["at"])
            elif event["kind"] == "metal_replay":
                report = draft_stats.setdefault("metal_replay", {})
                stage, status = event["stage"], event["status"]
                key = f"{stage}_{status}"
                report[key] = report.get(key, 0) + 1
                if status == "declined":
                    report["last_decline"] = event["reason"]
                else:
                    report[f"{stage}_dispatches"] = event["dispatches"]
                    report[f"{stage}_workspace_bytes"] = event["workspace_bytes"]
                if report[key] <= 2:
                    print(f"Metal {stage} {status} at {event['offset']}: "
                          f"{event['reason'] or str(event['dispatches']) + ' dispatches'}", flush=True)
            elif event["kind"] == "verification":
                panel_proofs.append(event)
                print("mlx-one panel", event["rows"], "rows at", event["offset"],
                      event["first_mismatch"] or "bitwise match", flush=True)
                m.write("decode", panel_proofs=panel_proofs, **draft_stats)

        stream = device_iterator(dev, str(PACK), _stream_bundle(
            bundle, "", TextGenerationOptions(max_tokens=OUTPUT, temperature=0., seed=SEED),
            lambda: not m.memory_safe(), context_length=CONTEXT, cache=handle.bundle.entries,
            cache_type_k="bf16", cache_type_v="bf16", on_execution=observe,
            _cache_runtime=runtime, _cache_handle=handle, _prepared_input_ids=tuple(ids),
            spec_type=spec, spec_draft_n_max=depth, speculative_stats=draft_stats,
            _ignore_eos=True, _token_events_only=True,
        ))
        finish = None
        try:
            for chunk in stream:
                if chunk.finish_reason:
                    finish = chunk.finish_reason
        except BaseException as exc:
            m.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            stream.close()
            dev.call(str(PACK), lambda: runtime.release(handle))
            stats = runtime.stats()
            projection_checks = {
                f"{index}/{form}": passed
                for index, layer in enumerate(bundle.model.layers)
                if layer.attention_projections is not None
                for form, passed in layer.attention_projections.proofs.items()
            }
            if getattr(bundle.model, "replay_error", None):
                draft_stats.setdefault("metal_replay", {})["last_decline"] = bundle.model.replay_error
            if projection_checks:
                draft_stats["projection_bank_checks"] = projection_checks
            affine_checks = {
                str(key): passed
                for key, passed in bundle.model.verify_stage_proofs.items()
                if key and key[0] == "affine"
            }
            if affine_checks:
                draft_stats["verify_affine_checks"] = affine_checks
            m.write("complete" if len(m.tokens) == OUTPUT else "incomplete",
                    finish=finish, error=m.error, reserved_request_bytes=reserve,
                    panel_proofs=panel_proofs, prefill_width_counts=prefill_width_counts,
                    decode_stage_timings_ms=decode_stage_timings_ms,
                    **draft_stats, cleanup=stats.active_handles == stats.reserved_bytes == stats.physical_bytes == 0)
    finally:
        if engine:
            engine.close()
        manager.unload()


def mtpf(ids):
    import mlx.core as mx
    import mtplx
    from mtplx.generation import generate_mtpk
    from mtplx.sampling import SamplerConfig

    t = time.perf_counter()
    rt = mtplx.load(PACK, mtp=True)
    load_s = time.perf_counter() - t
    mx.synchronize()
    mx.reset_peak_memory()
    m = Measure("mtplx", "DSpark depth 3", mx, ids, load_s)
    print("mtplx loaded", load_s, "version", mtplx.__version__, flush=True)
    m.write("prefill")
    def prefill(event):
        if "tokens_done" in event:
            m.prefilling(event["tokens_done"])
    def output(tokens):
        # A successful prefill is implicit by the first token callback.
        m.prefill = len(ids)
        m.output(tokens)
    try:
        result = generate_mtpk(
            rt, ids, max_tokens=OUTPUT, speculative_depth=3, seed=SEED,
            sampler=SamplerConfig(temperature=0., top_p=1., top_k=0),
            stop_token_ids=set(), token_callback=output, prefill_callback=prefill,
            repetition_stop=False, store_prefix_snapshot=False, abort_check=lambda: not m.memory_safe(),
        )
        native = {}
        for attr in ("tokens", "output_tokens", "prefill_toks", "drafted_tokens", "accepted_tokens",
                     "ttft_s", "decode_tok_s", "peak_memory_bytes", "stop_reason"):
            value = getattr(result.stats, attr, None)
            if isinstance(value, (int, float, str)):
                native[attr] = value
        m.write("complete" if len(m.tokens) == OUTPUT else "incomplete",
                engine_version=mtplx.__version__, engine_reported=native)
    except BaseException as exc:
        m.write("incomplete", error=f"{type(exc).__name__}: {exc}", engine_version=mtplx.__version__)
        raise


if __name__ == "__main__":
    backend = sys.argv[1]
    if backend == "prepare":
        prepare()
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        payload = json.loads((ROOT / "prompt.json").read_text())
        ids = payload["ids"]
        assert len(ids) == PROMPT and digest(ids) == payload["sha256"]
        if backend == "mtplx":
            mtpf(ids)
        else:
            reference_native_flags()
            mlxf(ids)
