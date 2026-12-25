"""Pinned affine SIMD/tile investigation: no model patch or promotion."""

import gc
import sys

from common import MarkedMetal, arguments, begin, benchmark, finish, import_file, metrics
from contracts import omlx_supported, verifier_supported


def main():
    parser = arguments(__doc__)
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()
    mx, record = begin(args, "verify-rows")
    from mlx_one.mlxboost.g03 import G03Config, gemv
    from mlx_one.mlxboost.native.capabilities import load_extension

    module = load_extension()
    print(
        "Powered by MTPLX — MTPLX by Youssof Altoukhi https://github.com/youssofal/MTPLX",
        flush=True,
    )
    upstream = import_file(
        args.run / "references/mtplx/mtplx/verify_kernels.py", "isolated_mtplx_verifier"
    )
    marked = MarkedMetal(mx)
    upstream.mx = marked.proxy()
    sys.path.insert(0, str(args.run / "native-probe"))
    try:
        import _upstream_probe as omlx

        record["omlx_build"] = "available"
    except ImportError as exc:
        omlx = None
        record["omlx_build"] = str(exc)
    record.update(
        cases=[],
        trials=args.trials,
        upstream_marker="one extra GPU-written uint32 per dispatch",
        model_speedup="NOT_TESTED; no speculative executor",
        kernel_promotion=False,
    )
    for bits in (4, 8):
        for dtype in ("float16", "bfloat16"):
            for group in (32, 64, 128):
                for k, n in ((896, 896), (2048, 2048), (896, 129)):
                    mx.random.seed(7)
                    dense = (mx.random.normal((n, k)) / k**0.5).astype(getattr(mx, dtype))
                    w, scales, biases = mx.quantize(dense, bits=bits, group_size=group)
                    mx.eval(w, scales, biases)
                    del dense
                    for rows in (1, 2, 4, 6, 8):
                        x = mx.random.normal((rows, k)).astype(getattr(mx, dtype))
                        mx.eval(x)
                        case = dict(
                            bits=bits,
                            dtype=dtype,
                            group=group,
                            K=k,
                            N=n,
                            M=rows,
                            candidates={},
                            rejected=[],
                            workload="synthetic; real model geometry or explicit N tail",
                        )

                        def reference(
                            x=x, w=w, scales=scales, biases=biases, bits=bits, group=group
                        ):
                            return mx.quantized_matmul(
                                x,
                                w,
                                scales=scales,
                                biases=biases,
                                bits=bits,
                                group_size=group,
                                transpose=True,
                            )

                        def disabled(
                            x=x, w=w, scales=scales, biases=biases, bits=bits, group=group
                        ):
                            return gemv(
                                x,
                                w,
                                scales,
                                biases,
                                bits=bits,
                                group_size=group,
                                config=G03Config(enabled=False),
                            )

                        expected = reference()
                        mx.eval(expected)
                        functions = dict(mlx_reference=reference, disabled_control=disabled)
                        traces = {}
                        if rows == 1:
                            trace = module.GemvTrace()
                            traces["g03_current"] = trace

                            def g03(
                                trace=trace,
                                x=x,
                                w=w,
                                scales=scales,
                                biases=biases,
                                bits=bits,
                                group=group,
                            ):
                                return module.quantized_gemv(
                                    x, w, scales, biases, bits=bits, group_size=group, trace=trace
                                )

                            functions["g03_current"] = g03
                        for split in (False, True):
                            label = "mtplx_splitk" if split else "mtplx_msg"
                            if not verifier_supported(
                                rows, k, n, bits, group, dtype, split_k=split
                            ):
                                case["rejected"].append(
                                    dict(candidate=label, reason="unsupported M/K/N alignment")
                                )
                                continue
                            fn = (
                                (upstream.vk_qmm_m4_ksplit if split else upstream.vk_qmm_m4)
                                if rows == 4
                                else (upstream.vk_qmm_m6_ksplit if split else upstream.vk_qmm_m6)
                            )

                            def verifier(
                                fn=fn,
                                x=x,
                                w=w,
                                scales=scales,
                                biases=biases,
                                bits=bits,
                                group=group,
                            ):
                                out = fn(x, w, scales, biases, bits=bits, group_size=group)
                                return out, marked.markers[-1]

                            functions[label] = verifier
                        for variant in (0, 4, 8):
                            label = "omlx_tile_" + str(variant)
                            if omlx is None or not omlx_supported(
                                rows, k, n, bits, group, dtype, variant
                            ):
                                case["rejected"].append(
                                    dict(
                                        candidate=label,
                                        reason="build unavailable or unsupported group/alignment",
                                    )
                                )
                                continue
                            trace = omlx.Trace()
                            traces[label] = trace

                            def tile(
                                trace=trace,
                                variant=variant,
                                x=x,
                                w=w,
                                scales=scales,
                                biases=biases,
                                bits=bits,
                                group=group,
                            ):
                                return omlx.qmm(
                                    x,
                                    w,
                                    scales,
                                    biases,
                                    bits=bits,
                                    group_size=group,
                                    variant=variant,
                                    trace=trace,
                                )

                            functions[label] = tile
                        for name, fn in list(functions.items()):
                            try:
                                out = fn()
                                actual = out[0] if isinstance(out, tuple) else out
                                mx.eval(out)
                                case["candidates"][name] = metrics(actual, expected, mx)
                                mx.synchronize()
                                resident = mx.get_active_memory()
                                mx.reset_peak_memory()
                                mx.eval(fn())
                                mx.synchronize()
                                case["candidates"][name]["single_call_peak_extra_bytes"] = max(
                                    0, mx.get_peak_memory() - resident
                                )
                            except (ValueError, RuntimeError) as exc:
                                case["candidates"][name] = dict(
                                    status="INCOMPATIBLE", error=str(exc)
                                )
                                del functions[name]
                        if "mlx_reference" not in functions:
                            raise RuntimeError("reference failed")
                        profiles = benchmark(functions, trials=args.trials, warmup=5, seed=7, mx=mx)
                        for name, result in profiles.items():
                            result["speedup"] = (
                                profiles["mlx_reference"]["median_ms"] / result["median_ms"]
                            )
                            case["candidates"][name]["profile"] = result
                            if name in traces:
                                case["candidates"][name]["materialized_dispatches"] = traces[
                                    name
                                ].dispatches
                        case["mtplx_materialized_dispatches"] = marked.count()
                        case["mtplx_marker_count"] = len(marked.markers)
                        assert case["mtplx_materialized_dispatches"] == len(marked.markers)
                        marked.markers.clear()
                        record["cases"].append(case)
                        print(
                            bits,
                            dtype,
                            group,
                            k,
                            n,
                            rows,
                            {
                                name: round(v["profile"]["speedup"], 3)
                                for name, v in case["candidates"].items()
                                if "profile" in v
                            },
                            flush=True,
                        )
                    gc.collect()
                    mx.synchronize()
                    mx.clear_cache()
    record["marked_shader_sources"] = marked.sources
    finish(args, record)


if __name__ == "__main__":
    main()
