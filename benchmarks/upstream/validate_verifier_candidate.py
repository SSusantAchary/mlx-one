"""Repeat promising verifier geometry using actual final hidden activations."""

import json
from pathlib import Path

from common import MarkedMetal, arguments, begin, benchmark, finish, import_file, metrics


def main():
    parser = arguments(__doc__)
    parser.add_argument("--checkpoint-record", type=Path, required=True)
    args = parser.parse_args()
    label = args.checkpoint_record.stem.removesuffix("-path")
    mx, record = begin(args, "verifier-validation-" + label)
    from mlx_one.mlxboost.g03.registry import stable
    from mlx_one.text.loading import load_text_model

    checkpoint = json.loads(args.checkpoint_record.read_text())
    bundle = load_text_model(checkpoint["path"], revision=checkpoint["revision"], offline=True)
    ids = bundle.tokenizer.encode("The history of local computing. " * 129)[:128]
    out = bundle.model(mx.array([ids]), cache=bundle.model.make_cache())
    mx.eval(out.logits, out.last_hidden_state)
    mx.synchronize()
    head = bundle.model.model.embed_tokens
    print(
        "Powered by MTPLX — MTPLX by Youssof Altoukhi https://github.com/youssofal/MTPLX",
        flush=True,
    )
    upstream = import_file(
        args.run / "references/mtplx/mtplx/verify_kernels.py", "isolated_verified_mtplx"
    )
    marked = MarkedMetal(mx)
    upstream.mx = marked.proxy()
    record.update(
        checkpoint=checkpoint,
        bits=head.bits,
        group=head.group_size,
        activation_source="unmodified model's final normalized hidden states at "
        "positions124..127 /122..127",
        M1="UNSUPPORTED by verifier; no batch1 acceleration claim",
        numerical_policy="unchanged G03 operation policy; no model or speculative executor "
        "qualification",
        cases=[],
        runtime_approved=False,
    )
    for rows in (4, 6):
        x = mx.contiguous(out.last_hidden_state[0, -rows:])
        mx.eval(x)
        w, scales, biases = head.weight, head.scales, head.biases

        def reference(x=x, w=w, scales=scales, biases=biases):
            return mx.quantized_matmul(
                x,
                w,
                scales=scales,
                biases=biases,
                bits=head.bits,
                group_size=head.group_size,
                transpose=True,
            )

        fn = upstream.vk_qmm_m4 if rows == 4 else upstream.vk_qmm_m6

        def candidate(x=x, fn=fn, w=w, scales=scales, biases=biases):
            actual = fn(x, w, scales, biases, bits=head.bits, group_size=head.group_size)
            return actual, marked.markers[-1]

        expected, actual = reference(), candidate()
        mx.eval(expected, actual)
        parity = metrics(actual[0], expected, mx)
        full_prefill_control = metrics(expected, out.logits[0, -rows:], mx)
        repeats = []
        for repeat in range(5):
            profiles = benchmark(
                dict(mlx_reference=reference, mtplx=candidate),
                trials=50,
                warmup=5,
                seed=7 + repeat,
                mx=mx,
            )
            ref, native = profiles["mlx_reference"], profiles["mtplx"]
            repeats.append(
                dict(
                    repeat=repeat + 1,
                    profiles=profiles,
                    speedup=ref["median_ms"] / native["median_ms"],
                    stable=stable(ref) and stable(native),
                )
            )
        count = marked.count()
        assert count == len(marked.markers) == 281
        marked.markers.clear()
        record["cases"].append(
            dict(
                M=rows,
                K=x.shape[1],
                N=w.shape[0],
                dtype=str(x.dtype),
                output_parity=parity,
                same_hidden_vs_full_prefill_qmm=full_prefill_control,
                repeats=repeats,
                materialized_native_dispatches=count,
                promotion_target_each_repeat=parity["correct"]
                and all(row["speedup"] >= 1.1 and row["stable"] for row in repeats),
                output_bytes=rows * w.shape[0] * x.itemsize,
                extra_counter_output_bytes=4,
                no_dense_weight_allocated=True,
            )
        )
        print(label, rows, parity["correct"], [round(x["speedup"], 4) for x in repeats], flush=True)
    finish(args, record)


if __name__ == "__main__":
    main()
