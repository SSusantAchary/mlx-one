"""Offline G03 candidate search. Never activates an experimental result."""

import argparse
import json

from .autotune import tune_gemv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bits", required=True, type=int, choices=[4, 8])
    parser.add_argument("--group-size", type=int, choices=[32, 64, 128], default=64)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--width", type=int, default=896)
    parser.add_argument("--outputs", type=int, default=896)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    path, proposal, record = tune_gemv(
        args.output,
        bits=args.bits,
        group_size=args.group_size,
        dtype=args.dtype,
        width=args.width,
        outputs=args.outputs,
        trials=args.trials,
        warmup=args.warmup,
    )
    print(
        json.dumps(
            dict(
                evidence=path.name,
                proposal=proposal.name,
                ranking=record["ranking"],
                approved_for_runtime=False,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
