"""Bounded independent Q4/Q8, FP16/BF16 and group-size evidence matrix."""

import argparse

from mlx_one.mlxboost.g03.autotune import tune_gemv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()
    for bits in (4, 8):
        for dtype in ("float16", "bfloat16"):
            for group in (32, 64, 128):
                for width, outputs in ((128, 3), (896, 128), (4096, 129)):
                    path, _, record = tune_gemv(
                        args.output,
                        bits=bits,
                        dtype=dtype,
                        group_size=group,
                        width=width,
                        outputs=outputs,
                        trials=args.trials,
                    )
                    print(
                        bits, dtype, group, width, outputs, record["ranking"], path.name, flush=True
                    )


if __name__ == "__main__":
    main()
