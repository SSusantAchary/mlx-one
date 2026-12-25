"""Real pinned weights; single-call versus amortized GPU submission windows."""

import json
import sys
import time
from pathlib import Path

from common import MarkedMetal, arguments, begin, benchmark, finish, import_file, metrics, sha
from contracts import omlx_supported, verifier_supported


def main():
    parser = arguments(__doc__)
    parser.add_argument("--checkpoint-record", type=Path, required=True)
    args = parser.parse_args()
    label = args.checkpoint_record.stem.removesuffix("-path")
    mx, record = begin(args, "affine-" + label)
    from mlx_one.mlxboost.g03 import G03Config, gemv
    from mlx_one.mlxboost.native.capabilities import load_extension
    from mlx_one.mlxboost.native.profiling import summary
    from mlx_one.text.loading import load_text_model

    checkpoint = json.loads(args.checkpoint_record.read_text())
    bundle = load_text_model(checkpoint["path"], revision=checkpoint["revision"], offline=True)
    mx.eval(bundle.model.parameters())
    module = load_extension()
    sys.path.insert(0, str(args.run / "native-probe"))
    import _upstream_probe as omlx

    print(
        "Powered by MTPLX — MTPLX by Youssof Altoukhi https://github.com/youssofal/MTPLX",
        flush=True,
    )
    upstream = import_file(
        args.run / "references/mtplx/mtplx/verify_kernels.py", "isolated_affine_verifier"
    )
    marked = MarkedMetal(mx)
    upstream.mx = marked.proxy()
    record.update(
        checkpoint=checkpoint,
        cases=[],
        checkpoint_sha256={
            p.name: sha(p)
            for p in Path(checkpoint["path"]).iterdir()
            if p.suffix in {".safetensors", ".json"}
        },
        notes="No model generation; random identical activation vectors, original packed "
        "checkpoint arrays. "
        "16 distinct evaluated input views prevent common-subexpression collapse. "
        "Wall time includes host work; no isolated GPU-command duration claim.",
    )
    layers = dict(bundle.model.named_modules())
    roles = {
        "q_proj": "model.layers.0.self_attn.q_proj",
        "gate_proj": "model.layers.0.mlp.gate_proj",
        "down_proj": "model.layers.0.mlp.down_proj",
        "lm_head": "model.embed_tokens",
    }
    for role, name in roles.items():
        layer = layers[name]
        w, scales, biases = layer.weight, layer.scales, layer.biases
        bits, group = layer.bits, layer.group_size
        n, packed = w.shape
        k, dtype = packed * (32 // bits), str(scales.dtype).rsplit(".", 1)[-1]
        for rows in (1, 4, 6):
            mx.random.seed(7)
            x = (mx.random.normal((rows, k)) / k**0.5).astype(scales.dtype)
            all_x = mx.stack([x] * 16)
            inputs = tuple(all_x[i] for i in range(16))
            mx.eval(inputs)
            for batch in (1, 16):
                chosen_inputs = inputs[:batch]
                case = dict(
                    role=role,
                    layer=name,
                    bits=bits,
                    group=group,
                    dtype=dtype,
                    M=rows,
                    K=k,
                    N=n,
                    calls_per_timing_window=batch,
                    candidates={},
                )
                traces = {}

                def stock(value, w=w, scales=scales, biases=biases, bits=bits, group=group):
                    return mx.quantized_matmul(
                        value,
                        w,
                        scales=scales,
                        biases=biases,
                        bits=bits,
                        group_size=group,
                        transpose=True,
                    )

                def disabled(value, w=w, scales=scales, biases=biases, bits=bits, group=group):
                    return gemv(
                        value,
                        w,
                        scales,
                        biases,
                        bits=bits,
                        group_size=group,
                        config=G03Config(enabled=False),
                    )

                single = dict(mlx_reference=stock, disabled_control=disabled)
                if rows == 1:
                    trace = module.GemvTrace()
                    traces["g03_current"] = trace

                    def g03(
                        value,
                        trace=trace,
                        w=w,
                        scales=scales,
                        biases=biases,
                        bits=bits,
                        group=group,
                    ):
                        return module.quantized_gemv(
                            value, w, scales, biases, bits=bits, group_size=group, trace=trace
                        )

                    single["g03_current"] = g03
                if omlx_supported(rows, k, n, bits, group, dtype, 4):
                    trace = omlx.Trace()
                    traces["omlx_tile4"] = trace

                    def tile(
                        value,
                        trace=trace,
                        w=w,
                        scales=scales,
                        biases=biases,
                        bits=bits,
                        group=group,
                    ):
                        return omlx.qmm(
                            value,
                            w,
                            scales,
                            biases,
                            bits=bits,
                            group_size=group,
                            variant=4,
                            trace=trace,
                        )

                    single["omlx_tile4"] = tile
                if verifier_supported(rows, k, n, bits, group, dtype):
                    fn = upstream.vk_qmm_m4 if rows == 4 else upstream.vk_qmm_m6

                    def verify(
                        value, fn=fn, w=w, scales=scales, biases=biases, bits=bits, group=group
                    ):
                        out = fn(value, w, scales, biases, bits=bits, group_size=group)
                        return out, marked.markers[-1]

                    single["mtplx_msg"] = verify
                functions = {
                    name: (
                        lambda fn=fn, chosen_inputs=chosen_inputs: tuple(
                            fn(value) for value in chosen_inputs
                        )
                    )
                    for name, fn in single.items()
                }
                expected = stock(inputs[0])
                mx.eval(expected)
                for candidate, fn in functions.items():
                    out = fn()
                    mx.eval(out)
                    first = out[0][0] if candidate == "mtplx_msg" else out[0]
                    final = out[-1][0] if candidate == "mtplx_msg" else out[-1]
                    case["candidates"][candidate] = dict(
                        first=metrics(first, expected, mx), last=metrics(final, expected, mx)
                    )
                profiles = benchmark(
                    functions, trials=50, warmup=5, seed=7, mx=mx, budget_seconds=180
                )
                for candidate, result in profiles.items():
                    result["per_call_median_ms"] = result["median_ms"] / batch
                    result["speedup"] = profiles["mlx_reference"]["median_ms"] / result["median_ms"]
                    case["candidates"][candidate]["profile"] = result
                    if candidate in traces:
                        case["candidates"][candidate]["materialized_dispatches"] = traces[
                            candidate
                        ].dispatches
                        assert traces[candidate].dispatches == 57 * batch
                case["mtplx_materialized_dispatches"] = marked.count()
                assert case["mtplx_materialized_dispatches"] == len(marked.markers)
                marked.markers.clear()
                # Graph-only CPU construction is never submitted/evaluated.
                # Exclude marker-backed MTPLX to avoid retaining/evaluating unused graphs.
                for candidate, fn in functions.items():
                    if candidate == "mtplx_msg":
                        continue
                    samples = []
                    before = traces[candidate].dispatches if candidate in traces else None
                    for _ in range(50):
                        start = time.perf_counter_ns()
                        unused = fn()
                        samples.append((time.perf_counter_ns() - start) / 1e6)
                        del unused
                    case["candidates"][candidate]["graph_construction_only"] = summary(samples)
                    if before is not None:
                        assert traces[candidate].dispatches == before
                record["cases"].append(case)
                print(
                    role,
                    rows,
                    batch,
                    {name: round(p["speedup"], 3) for name, p in profiles.items()},
                    flush=True,
                )
    finish(args, record)


if __name__ == "__main__":
    main()
