"""Longer isolated R/U generation diagnostic; never qualifies or approves G03."""

import json
import random
import resource
import time
from contextlib import nullcontext
from pathlib import Path

from common import arguments, begin, finish


def main():
    parser = arguments(__doc__)
    parser.add_argument("--checkpoint-record", type=Path, required=True)
    args = parser.parse_args()
    label = args.checkpoint_record.stem.removesuffix("-path")
    mx, record = begin(args, "sustained-" + label)
    from mlx_one.engine.observation import observe_request
    from mlx_one.engine.timing import RequestTiming
    from mlx_one.mlxboost.g03 import G03Config, adapt_model
    from mlx_one.mlxboost.native.registry import digest_json
    from mlx_one.text.generation import stream_generate
    from mlx_one.text.loading import load_text_model
    from mlx_one.text.schemas import TextGenerationOptions

    checkpoint = json.loads(args.checkpoint_record.read_text())
    bundle = load_text_model(checkpoint["path"], revision=checkpoint["revision"], offline=True)
    mx.eval(bundle.model.parameters())
    identity = digest_json(dict(repo=checkpoint["repo"], revision=checkpoint["revision"]))
    record.update(
        checkpoint=checkpoint,
        requested_output_tokens=128,
        eos_policy="respected, identical R/U policy",
        correctness="G03 remains UNQUALIFIED; existing failed logits/state and fresh-cache "
        "gates not waived",
        cases=[],
        promotion=False,
    )
    for context in (128, 4096):
        minimum = context * bundle.model.config.vocab_size * 4 + mx.get_active_memory()
        if context + 128 > bundle.context_length or minimum > 8 * 1024**3:
            record["cases"].append(
                dict(context=context, status="SKIPPED", reason="unchanged context/8GiB admission")
            )
            continue
        ids = bundle.tokenizer.encode("The history of local computing. " * (context + 1))[:context]
        prompt = bundle.tokenizer.decode(ids)
        assert len(bundle.tokenizer.encode(prompt)) == context

        def measure(backend, prompt=prompt, context=context):
            scope = (
                adapt_model(
                    bundle.model,
                    config=G03Config(enabled=True, experimental=True),
                    architecture=bundle.architecture,
                    model_identity=identity,
                )
                if backend == "forced_g03"
                else nullcontext(None)
            )
            setup = time.perf_counter_ns()
            with scope as session:
                setup_ms = (time.perf_counter_ns() - setup) / 1e6
                mx.synchronize()
                mx.reset_peak_memory()
                timing = RequestTiming(time.perf_counter())
                start = time.perf_counter_ns()
                with observe_request(timing.observe):
                    chunks = list(
                        stream_generate(
                            bundle,
                            prompt,
                            options=TextGenerationOptions(max_tokens=128, temperature=0, seed=7),
                        )
                    )
                mx.synchronize()
                if mx.get_peak_memory() > 8 * 1024**3:
                    raise MemoryError("working-memory admission exceeded")
                return dict(
                    backend=backend,
                    **timing.summary(),
                    adapter_setup_ms=setup_ms,
                    wall_ms=(time.perf_counter_ns() - start) / 1e6,
                    prefill_ms=timing.forward_ms["prefill"],
                    decode_ms=timing.forward_ms["decode"],
                    prefill_tps=context / (timing.forward_ms["prefill"] / 1000),
                    token_ids=[c.token_id for c in chunks if c.token_id is not None],
                    generated_tokens=chunks[-1].generated_tokens,
                    finish_reason=chunks[-1].finish_reason,
                    peak_mlx_bytes=mx.get_peak_memory(),
                    process_high_water_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    dispatch=session.report() if session is not None else None,
                )

        samples = dict(mlx_reference=[], forced_g03=[])
        for backend in samples:
            measure(backend)
        order = []
        rng = random.Random(7)
        for _ in range(5):
            names = list(samples)
            rng.shuffle(names)
            order.append(names)
            for name in names:
                samples[name].append(measure(name))
        comparisons = []
        for a, b in zip(samples["mlx_reference"], samples["forced_g03"], strict=True):
            equal = a["token_ids"] == b["token_ids"]
            first = next(
                (
                    i
                    for i, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"], strict=False))
                    if x != y
                ),
                None,
            )
            comparisons.append(
                dict(
                    token_ids_equal=equal,
                    first_token_divergence=first,
                    decode_ratio=b["decode_tokens_per_second"] / a["decode_tokens_per_second"],
                )
            )
        record["cases"].append(
            dict(
                context=context,
                status="MEASURED",
                input_ids_sha256=digest_json(ids),
                samples=samples,
                comparisons=comparisons,
                order=order,
                qualifies_sustained_length=all(
                    s["generated_tokens"] == 128 for rows in samples.values() for s in rows
                ),
            )
        )
        print(
            label,
            context,
            "ratios",
            [round(x["decode_ratio"], 3) for x in comparisons],
            "output tokens",
            {n: [s["generated_tokens"] for s in rows] for n, rows in samples.items()},
            flush=True,
        )
    finish(args, record)


if __name__ == "__main__":
    main()
