"""Bounded real-checkpoint G03 experiments; never creates runtime approval."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import resource
import statistics
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from admission import admit

from mlx_one.mlxboost.g03 import G03Config, adapt_model, reference_gemv, request_for
from mlx_one.mlxboost.g03.registry import qualified_kernel
from mlx_one.mlxboost.g03.schemas import TOLERANCES, geometry_key
from mlx_one.mlxboost.native.capabilities import (
    binary_sha256,
    file_sha256,
    load_extension,
    source_sha256,
)
from mlx_one.mlxboost.native.profiling import benchmark, environment
from mlx_one.mlxboost.native.registry import digest_json, write_immutable


def kernel_profiles(bundle, identity, directory, trials, mx):
    import mlx.nn as nn

    module = load_extension()
    seen, records, choices = set(), [], {}
    provenance = environment(mx)
    for name, layer in bundle.model.named_modules():
        if not isinstance(layer, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            continue
        if layer.mode != "affine" or layer.bits not in (4, 8):
            continue
        width = layer.weight.shape[1] * (32 // layer.bits)
        mx.random.seed(7)
        x = (mx.random.normal((1, width)) / math.sqrt(width)).astype(layer.scales.dtype)
        mx.eval(x)
        request = request_for(
            x,
            layer.weight,
            layer.scales,
            layer.biases,
            bits=layer.bits,
            group_size=layer.group_size,
            module=module,
        )
        key = geometry_key(request)
        if key in seen:
            continue
        seen.add(key)
        reason = request.capability_failure()
        if reason:
            records.append(dict(layer=name, reason=reason, geometry_key=key))
            continue

        def reference(layer=layer, x=x):
            return reference_gemv(
                x,
                layer.weight,
                layer.scales,
                layer.biases,
                bits=layer.bits,
                group_size=layer.group_size,
            )

        expected = reference()
        mx.eval(expected)
        atol, rtol = TOLERANCES[request.dtype]
        candidates = []
        functions = {"mlx_reference": reference}
        traces = {}
        max_threads = module.gemv_max_threads(x.dtype, layer.bits, layer.group_size)
        for threads in (64, 128, 256):
            row = dict(threadgroup_size=threads, correct=False)
            if threads > max_threads:
                row["reason"] = "unsupported_configuration"
                candidates.append(row)
                continue

            trace = module.GemvTrace()
            traces[threads] = trace

            def native(layer=layer, x=x, threads=threads, trace=trace):
                return module.quantized_gemv(
                    x,
                    layer.weight,
                    layer.scales,
                    layer.biases,
                    bits=layer.bits,
                    group_size=layer.group_size,
                    threadgroup_size=threads,
                    trace=trace,
                )

            actual = native()
            mx.eval(actual)
            delta = mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
            row.update(
                correct=bool(mx.allclose(actual, expected, atol=atol, rtol=rtol).item()),
                max_abs_error=float(mx.max(delta).item()),
            )
            if row["correct"]:
                functions[str(threads)] = native
            candidates.append(row)
        profiles = benchmark(functions, trials=trials, warmup=5, seed=7, mx=mx)
        for row in candidates:
            if row["threadgroup_size"] in traces:
                row["materialized_gpu_dispatches"] = traces[row["threadgroup_size"]].dispatches
                row["counter_scope"] = "correctness plus cold/warmup/measured evaluations"
            if str(row["threadgroup_size"]) in profiles:
                row["profile"] = profiles[str(row["threadgroup_size"])]
                row["speedup"] = (
                    profiles["mlx_reference"]["median_ms"] / row["profile"]["median_ms"]
                )
                row["kernel_target_passed"] = qualified_kernel(profiles["mlx_reference"], row)
        good = [r for r in candidates if r.get("kernel_target_passed")]
        if good:
            choices[key] = min(
                good, key=lambda r: (r["profile"]["median_ms"], r["threadgroup_size"])
            )["threadgroup_size"]
        record = dict(
            schema_version=1,
            milestone="G03",
            operation=request.operation,
            request=asdict(request),
            model_identity=identity,
            representative_layer=name,
            geometry_key=key,
            atol_rtol=[atol, rtol],
            environment=provenance,
            implementation_sha256=source_sha256(),
            binary_sha256=binary_sha256(),
            reference_profile=profiles["mlx_reference"],
            candidates=candidates,
            approved_for_runtime=False,
            status="EXPERIMENTAL",
        )
        path = write_immutable(directory, record)
        records.append(
            dict(geometry_key=key, evidence=path.name, selected_experiment=choices.get(key))
        )
    return dict(
        model_identity=identity,
        choices=choices,
        implementation_sha256=source_sha256(),
        binary_sha256=binary_sha256(),
        chip=provenance["device"].get("device_name"),
        gpu_architecture=provenance["device"].get("architecture"),
        os_version=provenance["macos"],
        evidence=records,
        approved_for_runtime=False,
    )


def compare(a, b, mx):
    dtype = str(a.dtype).rsplit(".", 1)[-1]
    from mlx_one.inference_baseline import TOLERANCES as existing

    atol, rtol = existing.get(dtype, existing["float32"])
    delta = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
    return dict(
        dtype=dtype,
        atol=atol,
        rtol=rtol,
        max_abs_error=float(mx.max(delta).item()),
        within_tolerance=bool(mx.allclose(a, b, atol=atol, rtol=rtol).item()),
    )


def forced_parity(bundle, prompt_ids, identity, plan, mx):
    # Independent cached/native/fresh reference paths. Existing failed reference
    # cache-vs-fresh behavior stays a separate failed gate.
    ref_cache = bundle.model.make_cache()
    ref = bundle.model(mx.array([prompt_ids]), cache=ref_cache).logits[:, -1:, :]
    mx.eval(ref)
    target_cache = bundle.model.make_cache()
    checks = []
    with adapt_model(
        bundle.model,
        config=G03Config(enabled=True, experimental=True),
        architecture=bundle.architecture,
        model_identity=identity,
        experimental_plan=plan,
    ):
        target = bundle.model(mx.array([prompt_ids]), cache=target_cache).logits[:, -1:, :]
        mx.eval(target)
        checks.append(dict(phase="prefill", **compare(ref, target, mx)))
    full_ids = list(prompt_ids)
    fresh_checks = []
    for _ in range(3):
        token = int(mx.argmax(ref[0, 0]).item())
        full_ids.append(token)
        ref = bundle.model(mx.array([[token]]), cache=ref_cache).logits[:, -1:, :]
        mx.eval(ref)
        with adapt_model(
            bundle.model,
            config=G03Config(enabled=True, experimental=True),
            architecture=bundle.architecture,
            model_identity=identity,
            experimental_plan=plan,
        ):
            target = bundle.model(mx.array([[token]]), cache=target_cache).logits[:, -1:, :]
            mx.eval(target)
        check = compare(ref, target, mx)
        check["greedy_agreement"] = int(mx.argmax(ref[0, 0]).item()) == int(
            mx.argmax(target[0, 0]).item()
        )
        checks.append(dict(phase="decode", **check))
        fresh = bundle.model(mx.array([full_ids]), cache=bundle.model.make_cache()).logits[
            :, -1:, :
        ]
        mx.eval(fresh)
        fresh_checks.append(compare(ref, fresh, mx))
    state = []
    for a, b in zip(ref_cache, target_cache, strict=True):
        for left, right in zip(a.state(), b.state(), strict=True):
            mx.eval(left, right)
            state.append(compare(left, right, mx))
    return dict(
        logits=checks,
        state=state,
        reference_cached_vs_fresh=fresh_checks,
        logits_passed=all(r["within_tolerance"] for r in checks),
        greedy_passed=all(r.get("greedy_agreement", True) for r in checks),
        state_passed=all(r["within_tolerance"] for r in state),
        reference_fresh_gate=(
            all(r["within_tolerance"] for r in fresh_checks) if fresh_checks else "NOT_RUN"
        ),
    )


def measure(bundle, prompt, identity, plan, backend, mx, *, inventory=False):
    import mlx.nn as nn

    from mlx_one.engine.observation import observe_request
    from mlx_one.engine.timing import RequestTiming
    from mlx_one.mlxboost.g03.adapters import G03Embedding, G03Linear
    from mlx_one.text.generation import stream_generate
    from mlx_one.text.schemas import TextGenerationOptions

    context = (
        adapt_model(
            bundle.model,
            config=G03Config(enabled=True, experimental=True),
            architecture=bundle.architecture,
            model_identity=identity,
            experimental_plan=plan if backend == "g03_custom" else None,
        )
        if backend != "mlx_reference"
        else nullcontext(None)
    )
    setup = time.perf_counter_ns()
    with context as session:
        setup_ms = (time.perf_counter_ns() - setup) / 1e6
        layers = {
            id(layer): name
            for name, layer in bundle.model.named_modules()
            if isinstance(layer, (nn.QuantizedLinear, nn.QuantizedEmbedding))
        }
        codes = {
            cls.__dict__[method].__code__
            for cls, method in (
                (nn.QuantizedLinear, "__call__"),
                (nn.QuantizedEmbedding, "as_linear"),
                (G03Linear, "__call__"),
                (G03Embedding, "as_linear"),
            )
        }
        counts = {}
        previous_profiler = sys.getprofile()

        def profile(frame, event, arg):
            if event != "call" or frame.f_code not in codes:
                return
            layer = frame.f_locals.get("self")
            name = layers.get(id(layer))
            if name is None:
                return
            parent = frame.f_back
            if (
                parent is not None
                and parent.f_code in codes
                and parent.f_locals.get("self") is layer
            ):
                return  # subclass -> super is one operation
            row = counts.setdefault(name, dict(total_operations=0, batch1_operations=0))
            row["total_operations"] += 1
            x = frame.f_locals.get("x")
            if x is not None and x.ndim and math.prod(x.shape[:-1]) == 1:
                row["batch1_operations"] += 1

        mx.synchronize()
        mx.reset_peak_memory()
        started = time.perf_counter_ns()
        timing = RequestTiming(time.perf_counter())
        try:
            if inventory:
                sys.setprofile(profile)
            with observe_request(timing.observe):
                chunks = list(
                    stream_generate(
                        bundle,
                        prompt,
                        options=TextGenerationOptions(max_tokens=16, temperature=0, seed=7),
                    )
                )
        finally:
            if inventory:
                sys.setprofile(previous_profiler)
        mx.synchronize()
        wall = (time.perf_counter_ns() - started) / 1e6
        ids = [c.token_id for c in chunks if c.token_id is not None]
        report = dict(
            backend=backend,
            wall_ms=wall,
            adapter_setup_ms=setup_ms,
            **timing.summary(),
            prefill_ms=timing.forward_ms["prefill"],
            decode_ms=timing.forward_ms["decode"],
            prefill_tokens_per_second=timing.prefill_tokens / (timing.forward_ms["prefill"] / 1000),
            token_ids=ids,
            actual_output_tokens=chunks[-1].generated_tokens,
            mlx_peak_bytes=mx.get_peak_memory(),
            mlx_active_bytes=mx.get_active_memory(),
            mlx_cache_bytes=mx.get_cache_memory(),
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            dispatch=session.report() if hasattr(session, "report") else session,
        )
        if inventory:
            native = {
                r["layer"]: r["materialized_native_dispatches"]
                for r in (report["dispatch"] or {}).get("layers", [])
            }
            for name, row in counts.items():
                row["materialized_native_dispatches"] = native.get(name, 0)
                row["stock_operations"] = row["total_operations"] - native.get(name, 0)
            report["layer_inventory"] = counts
            report["timing_excluded_from_performance"] = True
            report["inventory_scope"] = (
                "separate instrumented generation; Python method counts, "
                "native encoded GPU dispatches checked after synchronization; "
                "stock is operation count"
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=[128, 4096, 32768])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--kernel-trials", type=int, default=30)
    parser.add_argument("--memory-gib", type=float, default=8)
    args = parser.parse_args()
    if not 3 <= args.repeats <= 10 or not 1 <= args.memory_gib <= 8:
        parser.error("repeats 3..10 and working budget 1..8 GiB required")
    import mlx.core as mx

    from mlx_one.text.loading import load_text_model

    checkpoint = json.loads(args.checkpoint_record.read_text())
    root = Path(checkpoint["path"])
    hashes = {
        p.name: file_sha256(p)
        for p in sorted(root.iterdir())
        if p.is_file() and p.suffix in {".json", ".safetensors", ".model"}
    }
    identity = digest_json(
        dict(repo=checkpoint["repo"], revision=checkpoint["revision"], files=hashes)
    )
    started = time.perf_counter_ns()
    bundle = load_text_model(root, revision=checkpoint["revision"], offline=True)
    mx.eval(bundle.model.parameters())
    mx.synchronize()
    load_ms = (time.perf_counter_ns() - started) / 1e6
    plan = kernel_profiles(bundle, identity, args.output / "kernels", args.kernel_trials, mx)
    write_immutable(args.output / "plans", plan)
    record = dict(
        schema_version=1,
        milestone="G03",
        model=checkpoint["repo"],
        revision=checkpoint["revision"],
        checkpoint_files_sha256=hashes,
        model_identity=identity,
        model_architecture=bundle.architecture,
        quantization=bundle.quantization,
        environment=environment(mx),
        load_ms=load_ms,
        kernel_plan=plan,
        approved_for_runtime=False,
        status="EXPERIMENTAL",
        cases=[],
        notes="B1 fresh FP16 KV; EOS respected; timing includes generation/stream assembly; "
        "adapter setup and model load separate; HTTP/SSE unmeasured; OS thermals uncontrolled",
    )
    budget = int(args.memory_gib * 1024**3)
    for context in args.contexts:
        admission = admit(
            context,
            bundle.context_length,
            bundle.model.config.vocab_size,
            mx.get_active_memory(),
            budget,
        )
        if not admission["admitted"]:
            record["cases"].append(dict(status="skipped", **admission))
            continue
        text = "The history of local computing. " * (context + 1)
        ids = bundle.tokenizer.encode(text)[:context]
        prompt = bundle.tokenizer.decode(ids)
        ids = bundle.tokenizer.encode(prompt)
        if len(ids) != context:
            raise RuntimeError("exact prompt-token roundtrip failed")
        cold = {
            backend: measure(bundle, prompt, identity, plan, backend, mx)
            for backend in ("mlx_reference", "g03_custom", "g03_unfiltered")
        }
        parity = forced_parity(bundle, ids, identity, plan, mx)
        unfiltered_parity = forced_parity(bundle, ids, identity, None, mx)
        for backend in cold:
            measure(bundle, prompt, identity, plan, backend, mx)  # warmup
        samples = {backend: [] for backend in cold}
        order = []
        rng = random.Random(7)
        for _ in range(args.repeats):
            names = list(samples)
            rng.shuffle(names)
            order.append(names)
            for backend in names:
                row = measure(bundle, prompt, identity, plan, backend, mx)
                if row["mlx_peak_bytes"] > budget:
                    raise MemoryError("G03 working-memory budget exceeded")
                samples[backend].append(row)
        reference = samples["mlx_reference"]
        custom = samples["g03_custom"]
        speedups = [
            b["decode_tokens_per_second"] / a["decode_tokens_per_second"]
            for a, b in zip(reference, custom, strict=True)
        ]
        greedy = all(
            a["token_ids"] == b["token_ids"] for a, b in zip(reference, custom, strict=True)
        )
        active = all(
            (r.get("dispatch") or {})
            .get("dispatch_calls", {})
            .get(f"quantized_gemv_q{bundle.quantization['bits']}", 0)
            > 0
            for r in custom
        )
        checks = dict(
            logits=parity["logits_passed"],
            deterministic_generation=greedy,
            state_parity=parity["state_passed"] and parity["reference_fresh_gate"] is True,
            decode_improvement_5pct=all(v >= 1.05 for v in speedups),
            memory=all(
                b["mlx_peak_bytes"]
                <= a["mlx_peak_bytes"] + max(64 * 1024**2, int(a["mlx_peak_bytes"] * 0.05))
                for a, b in zip(reference, custom, strict=True)
            ),
            repeats=True,
            native_dispatch_observed=active,
        )
        unfiltered = samples["g03_unfiltered"]
        raw_ratios = [
            b["decode_tokens_per_second"] / a["decode_tokens_per_second"]
            for a, b in zip(reference, unfiltered, strict=True)
        ]
        raw_ids_equal = all(
            a["token_ids"] == b["token_ids"] for a, b in zip(reference, unfiltered, strict=True)
        )
        inventories = {
            backend: measure(bundle, prompt, identity, plan, backend, mx, inventory=True)
            for backend in cold
        }
        if any(inventories[b]["token_ids"] != samples[b][0]["token_ids"] for b in inventories):
            raise RuntimeError("instrumented inventory changed generation")
        record["cases"].append(
            dict(
                context=context,
                admission=admission,
                status="measured",
                input_ids_sha256=digest_json(ids),
                parity=parity,
                unfiltered_parity=unfiltered_parity,
                cold=cold,
                samples=samples,
                instrumented_layer_inventory=inventories,
                randomized_order=order,
                decode_speedups=speedups,
                median_decode_speedup=statistics.median(speedups),
                qualification_checks=checks,
                unfiltered_decode_speedups=raw_ratios,
                unfiltered_generation_agreement=raw_ids_equal,
                cold_scope="first generation per backend after offline kernel search; "
                "not process-cold; see separate cold_model.py records",
                promotion_target_passed=all(checks.values()),
            )
        )
        print(checkpoint["repo"], context, "decode ratios", speedups, "checks", checks, flush=True)
        write_immutable(args.output / "progress", record)
    path = write_immutable(args.output, record)
    print("FINAL", path, flush=True)
    del bundle
    gc.collect()
    mx.synchronize()
    mx.clear_cache()


if __name__ == "__main__":
    main()
