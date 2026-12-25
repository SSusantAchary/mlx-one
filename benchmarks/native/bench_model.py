"""Offline reference model sanity benchmark. No model downloads or native model routing.

Use an existing qualified local checkpoint. This script records diagnostic timing;
it cannot promote support, precision or cache qualification.
"""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from mlx_one.mlxboost.native.capabilities import file_sha256
from mlx_one.mlxboost.native.profiling import benchmark, environment, export_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--context", type=int, choices=[128, 4096, 32768], default=128)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if not args.checkpoint.is_dir():
        parser.error("checkpoint absent; this command never downloads assets")
    if not 1 <= args.output_tokens <= 128:
        parser.error("output tokens must be 1..128")
    import mlx.core as mx

    from mlx_one.engine.observation import observe_request
    from mlx_one.engine.timing import RequestTiming
    from mlx_one.text.generation import stream_generate
    from mlx_one.text.loading import load_text_model
    from mlx_one.text.schemas import TextGenerationOptions

    # Hash outside all timing windows. Only artifact basenames enter the report.
    hashes = {
        p.name: file_sha256(p)
        for p in sorted(args.checkpoint.iterdir())
        if p.is_file() and p.suffix in {".safetensors", ".json", ".model"}
    }
    mx.synchronize()
    started = time.perf_counter_ns()
    bundle = load_text_model(args.checkpoint, revision=args.revision, offline=True)
    mx.eval(bundle.model.parameters())
    mx.synchronize()
    load_ms = (time.perf_counter_ns() - started) / 1e6
    tokens = bundle.tokenizer.encode("The history of local computing. " * (args.context + 1))
    prompt = bundle.tokenizer.decode(tokens[: args.context])
    actual_tokens = bundle.tokenizer.encode(prompt)
    if len(actual_tokens) != args.context:
        raise RuntimeError("tokenizer roundtrip did not preserve exact context length")
    options = TextGenerationOptions(max_tokens=args.output_tokens, temperature=0, seed=7)
    phases = []
    session = [bundle]

    def run():
        timing = RequestTiming(time.perf_counter())
        with observe_request(timing.observe):
            chunks = list(stream_generate(session[0], prompt, options=options))
        serialization_started = time.perf_counter_ns()
        serialized = json.dumps(
            {
                "text": "".join(c.text for c in chunks),
                "generated_tokens": chunks[-1].generated_tokens,
            }
        )
        serialization_ms = (time.perf_counter_ns() - serialization_started) / 1e6
        phases.append(
            dict(
                **timing.summary(),
                prefill_ms=timing.forward_ms["prefill"],
                decode_ms=timing.forward_ms["decode"],
                tokenization_ms=timing.tokenization_ms,
                output_serialization_ms=serialization_ms,
                output_sha256=hashlib.sha256(serialized.encode()).hexdigest(),
            )
        )
        # stream_generate is blocking and materializes every accepted token.

    record = dict(
        schema_version=1,
        scope="model",
        backend="reference_dense",
        status="diagnostic_only",
        environment=environment(mx),
        workload=dict(
            model_architecture=bundle.architecture,
            revision=args.revision,
            checkpoint_files_sha256=hashes,
            quantization=json.loads((args.checkpoint / "config.json").read_text()).get(
                "quantization"
            ),
            batch=1,
            cache_type="f16",
            prefix_reuse=False,
            context_tokens=len(actual_tokens),
            output_tokens_requested=args.output_tokens,
            temperature=0,
            seed=7,
        ),
        load_ms=load_ms,
        profiles=benchmark(
            {"reference_dense": run}, mx=mx, warmup=1, trials=args.trials, budget_seconds=600
        ),
        phase_samples=phases,
        phase_order="cold first request, one warmup, measured requests",
        http_sse="not measured",
        native_model_execution=False,
        skipped=[],
    )
    cleanup_started = time.perf_counter_ns()
    session.clear()
    del bundle
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    record["cleanup_ms"] = (time.perf_counter_ns() - cleanup_started) / 1e6
    print(export_report(args.output, record))


if __name__ == "__main__":
    main()
