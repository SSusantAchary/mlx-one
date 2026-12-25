"""Isolated two-output residual/RMSNorm and upstream SwiGLU experiments."""

import ast
import hashlib
import re

from common import MarkedMetal, arguments, begin, benchmark, finish, metrics

# Original research shader. Preserve the LP sum and normalized-value cast that
# distinguish MLX-One's exact graph from the inspected ZMLX residual kernels.
RESIDUAL_SOURCE = """
using namespace metal;
uint row = threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
threadgroup float sums[4];
float total = 0;
for (uint col = tid; col < WIDTH; col += 128) {
    T h = T(x[row * WIDTH + col] + residual[row * WIDTH + col]);
    summed[row * WIDTH + col] = h;
    total += float(h) * float(h);
}
total = simd_sum(total);
if (lane == 0) sums[sg] = total;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    float part = lane < 4 ? sums[lane] : 0.0f;
    float mean_square = simd_sum(part) / float(WIDTH);
    if (lane == 0) sums[0] = rsqrt(mean_square + 1e-6f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint col = tid; col < WIDTH; col += 128) {
    T h = T(x[row * WIDTH + col] + residual[row * WIDTH + col]);
    T normalized = T(float(h) * sums[0]);
    out[row * WIDTH + col] = T(normalized * weight[col]);
}
"""


def main():
    args = arguments(__doc__).parse_args()
    mx, record = begin(args, "fused-patterns")
    from mlx_one.models.shared.reference_activations import swiglu

    marked = MarkedMetal(mx)
    residual_kernel = marked.factory(
        name="research_rounded_residual_rmsnorm",
        input_names=["x", "residual", "weight"],
        output_names=["summed", "out"],
        source=RESIDUAL_SOURCE,
    )
    tree = ast.parse((args.run / "references/zmlx/src/zmlx/kernels/transformer.py").read_text())
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_swiglu2_fwd_kernel"
    )
    zmlx_source = next(
        ast.literal_eval(n.value)
        for n in function.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "source" for t in n.targets)
    )
    msl = (args.run / "references/zmlx/src/zmlx/msl.py").read_text()
    header = re.search(
        r"template <typename T>\ninline T kk_sigmoid\(T x\) \{.*?\n\}", msl, re.S
    ).group()
    activation_kernel = marked.factory(
        name="research_zmlx_swiglu2",
        input_names=["gate", "up"],
        output_names=["out"],
        source=zmlx_source,
        header="using namespace metal;\n" + header,
    )
    record.update(
        cases=[],
        G01="research-only compatible two-output prototype",
        G02="pinned ZMLX shader/header extraction; unchanged arithmetic plus marker",
        prototype_qualified=False,
        source_hashes=dict(
            residual=hashlib.sha256(RESIDUAL_SOURCE.encode()).hexdigest(),
            swiglu=hashlib.sha256((header + zmlx_source).encode()).hexdigest(),
        ),
        exclusions=[
            "No Qwen or other model patch",
            "Gemma3 GELU",
            "GPT-OSS clipped alpha/+1",
            "mixed dtypes or noncontiguous inputs; no implicit copies benchmarked",
        ],
    )
    for dtype in (mx.float16, mx.bfloat16):
        for rows in (1, 4, 6, 128, 4096):
            for width in (896, 2048):
                mx.random.seed(7)
                x, residual = [mx.random.normal((rows, width)).astype(dtype) for _ in range(2)]
                weight = mx.random.normal((width,)).astype(dtype)
                mx.eval(x, residual, weight)

                def eager(x=x, residual=residual, weight=weight):
                    h = x + residual
                    return h, mx.fast.rms_norm(h, weight, 1e-6)

                compiled = mx.compile(eager)

                def native(
                    x=x, residual=residual, weight=weight, rows=rows, width=width, dtype=dtype
                ):
                    result = residual_kernel(
                        inputs=[x, residual, weight],
                        template=[("T", dtype), ("WIDTH", width)],
                        grid=(128, rows, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(rows, width), (rows, width)],
                        output_dtypes=[dtype, dtype],
                    )
                    return *result, marked.markers[-1]

                expected = eager()
                actual = native()
                mx.eval(expected, actual)
                case = dict(
                    operation="G01",
                    M=rows,
                    width=width,
                    dtype=str(dtype),
                    summed=metrics(actual[0], expected[0], mx),
                    norm=metrics(actual[1], expected[1], mx),
                )
                assert case["summed"]["exact"], "residual rounding changed"
                case["profiles"] = benchmark(
                    dict(eager=eager, compiled=compiled, native=native),
                    trials=50,
                    warmup=5,
                    seed=7,
                    mx=mx,
                )
                unrounded = x.astype(mx.float32) + residual.astype(mx.float32)
                zmlx_equation = (
                    unrounded
                    * mx.rsqrt(mx.mean(unrounded * unrounded, axis=-1, keepdims=True) + 1e-6)
                    * weight.astype(mx.float32)
                ).astype(dtype)
                case["zmlx_equation_only_not_kernel"] = metrics(zmlx_equation, expected[1], mx)
                case["native_dispatches"] = marked.count()
                assert case["native_dispatches"] == 57
                marked.markers.clear()
                record["cases"].append(case)
            for width in (4864, 8192):
                mx.random.seed(7)
                gate, up = [mx.random.normal((rows, width)).astype(dtype) for _ in range(2)]
                mx.eval(gate, up)

                def eager_activation(gate=gate, up=up):
                    import mlx.nn as nn

                    return nn.silu(gate) * up

                def reference(gate=gate, up=up):
                    return swiglu(gate, up)

                def native_activation(gate=gate, up=up, rows=rows, width=width, dtype=dtype):
                    result = activation_kernel(
                        inputs=[gate, up],
                        template=[("T", dtype)],
                        grid=(rows * width, 1, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(rows, width)],
                        output_dtypes=[dtype],
                    )
                    return result[0], marked.markers[-1]

                expected, actual = reference(), native_activation()
                mx.eval(expected, actual)
                case = dict(
                    operation="G02",
                    M=rows,
                    width=width,
                    dtype=str(dtype),
                    output=metrics(actual[0], expected, mx),
                )
                case["profiles"] = benchmark(
                    dict(eager=eager_activation, compiled=reference, native=native_activation),
                    trials=50,
                    warmup=5,
                    seed=7,
                    mx=mx,
                )
                case["native_dispatches"] = marked.count()
                assert case["native_dispatches"] == 57
                marked.markers.clear()
                record["cases"].append(case)
            print(dtype, rows, "G01/G02 measured", flush=True)
    record["shader_sources"] = marked.sources
    finish(args, record)


if __name__ == "__main__":
    main()
