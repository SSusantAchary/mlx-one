"""Standalone stock-MLX reproducer; needs only MLX, NumPy and saved packed inputs."""

import argparse
import json
from importlib.metadata import version

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--execute-gpu", action="store_true")
    args = parser.parse_args()
    if not args.execute_gpu:
        parser.error("requires explicit --execute-gpu and normal execution approval")
    import mlx.core as mx

    assert version("mlx") == version("mlx-metal") == "0.32.2"
    with np.load(args.inputs, allow_pickle=False) as saved:
        weight = mx.array(saved["packed_weight"])
        original_x = mx.array(saved["x"])
        original_s, original_b = mx.array(saved["scales"]), mx.array(saved["biases"])
    assert weight.dtype == mx.uint32 and weight.shape[1] * 4 == original_x.shape[-1]
    rows = []
    for dtype, atol in [(mx.float16, 0.01), (mx.bfloat16, 0.05)]:
        x, scales, biases = [a.astype(dtype) for a in (original_x, original_s, original_b)]
        vector = mx.quantized_matmul(
            x, weight, scales=scales, biases=biases, bits=8, group_size=64, transpose=True
        )
        repeated = mx.quantized_matmul(
            x, weight, scales=scales, biases=biases, bits=8, group_size=64, transpose=True
        )
        mx.eval(vector, repeated)
        mx.synchronize()
        assert bool(mx.all(vector == repeated).item())
        for m in (1, 2, 4, 6, 8, 12, 13, 128):
            matrix_x = mx.contiguous(mx.broadcast_to(x, (m, x.shape[-1])))
            out = mx.quantized_matmul(
                matrix_x,
                weight,
                scales=scales,
                biases=biases,
                bits=8,
                group_size=64,
                transpose=True,
            )[-1:]
            mx.eval(out)
            mx.synchronize()
            delta = mx.abs(out.astype(mx.float32) - vector.astype(mx.float32))
            coordinate = int(mx.argmax(delta.reshape(-1)).item())
            rows.append(
                dict(
                    M=m,
                    dtype=str(dtype),
                    max_abs_error=float(mx.max(delta).item()),
                    exact=bool(mx.all(out == vector).item()),
                    policy_allclose=bool(mx.allclose(out, vector, atol=atol, rtol=0.01).item()),
                    coordinate=[0, coordinate],
                    actual=float(out[0, coordinate].item()),
                    vector=float(vector[0, coordinate].item()),
                    atol=atol,
                    rtol=0.01,
                )
            )
    record = dict(
        mlx=version("mlx"),
        device=mx.device_info(),
        rows=rows,
        scope="affine operation only; separate projection bias intentionally excluded",
        dtype_scope="original FP16 or explicitly cast BF16 metadata/input, unchanged uint32 "
        "packed weights",
        cache_used=False,
        model_patch=False,
    )
    with open(args.output, "x") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
