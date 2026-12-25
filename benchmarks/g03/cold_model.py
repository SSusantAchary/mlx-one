"""One fresh-process first model request; separate from offline kernel search."""

import argparse
import time
from pathlib import Path

from admission import admit
from model_campaign import measure

from mlx_one.mlxboost.native.profiling import environment
from mlx_one.mlxboost.native.registry import read_json, write_immutable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-record", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--backend", choices=["mlx_reference", "g03_custom", "g03_unfiltered"], required=True
    )
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    checkpoint = read_json(args.checkpoint_record)
    plan = read_json(args.plan)
    started = time.perf_counter_ns()
    import mlx.core as mx

    from mlx_one.text.loading import load_text_model

    mx.synchronize()
    initialization_ms = (time.perf_counter_ns() - started) / 1e6
    started = time.perf_counter_ns()
    bundle = load_text_model(checkpoint["path"], revision=checkpoint["revision"], offline=True)
    mx.eval(bundle.model.parameters())
    mx.synchronize()
    loading_ms = (time.perf_counter_ns() - started) / 1e6
    admission = admit(
        args.context, bundle.context_length, bundle.model.config.vocab_size, mx.get_active_memory()
    )
    if not admission["admitted"]:
        print(
            write_immutable(
                args.output, dict(status="skipped", admission=admission, approved_for_runtime=False)
            )
        )
        return
    ids = bundle.tokenizer.encode("The history of local computing. " * (args.context + 1))[
        : args.context
    ]
    prompt = bundle.tokenizer.decode(ids)
    if len(bundle.tokenizer.encode(prompt)) != args.context:
        raise SystemExit("exact token roundtrip failed")
    row = measure(bundle, prompt, plan["model_identity"], plan, args.backend, mx)
    record = dict(
        schema_version=1,
        milestone="G03",
        scope="fresh_process_model_startup",
        model=checkpoint["repo"],
        revision=checkpoint["revision"],
        context=args.context,
        admission=admission,
        initialization_ms=initialization_ms,
        model_load_ms=loading_ms,
        first_request=row,
        environment=environment(mx),
        approved_for_runtime=False,
        notes="No kernel search or parity calls precede this request; "
        "OS/driver caches and thermals are uncontrolled",
    )
    print(write_immutable(args.output, record))


if __name__ == "__main__":
    main()
