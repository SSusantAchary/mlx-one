"""Warmed packed-projection benchmark for the Inkling DSpark verifier panel.

Compares the verifier's shared-panel Metal kernel (``verify.affine_panel``) with
the per-row fallback it replaces and with stock MLX ``quantized_matmul`` on the
same packed weight. The weight format is the Bare Speed pack layout: 4-bit
codes, group size 64, BF16 scales and biases.

The default shapes are the packed matrices the verifier reads, largest first.
``unembed`` is the single hottest packed projection in one verification round;
``wq_du`` is the hottest per-visit attention projection and the one the
scorecard first saw diverge at two rows.

Run from the repository root:

    .venv/bin/python benchmarks/inkling/bench_verify_projection.py
    .venv/bin/python benchmarks/inkling/bench_verify_projection.py --rows 1 2 4 --trials 50
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

BITS = 4
GROUP = 64

# (output rows, input columns) of the packed matrices the verifier reads.
SHAPES = {
    "unembed": (201024, 2304),
    "wq_du": (3072, 2304),
    "gate_attn": (3072, 2304),
    "wo_ud": (2304, 3072),
    "wk_dv": (1024, 2304),
    "wv_dv": (1024, 2304),
    "wr_du": (384, 2304),
    "attn_bank_q_r_gate": (3072 + 384 + 3072, 2304),
}


def _p95(samples):
    ordered = sorted(samples)
    index = (len(ordered) - 1) * 0.95
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def _timed(fn, mx):
    mx.synchronize()
    started = time.perf_counter_ns()
    out = fn()
    mx.eval(out)
    mx.synchronize()
    return (time.perf_counter_ns() - started) / 1e6


def _same_bits(actual, reference, mx):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return False
    view = mx.uint32 if actual.dtype.size == 4 else mx.uint16
    return bool(mx.array_equal(actual.view(view), reference.view(view)).item())


def _make_weight(mx, n, k, seed):
    from mlx_one.models.language.inkling2.precision import AffineWeight

    mx.random.seed(seed)
    words = k * BITS // 32
    groups = k // GROUP
    codes = mx.random.randint(0, 2**32, (n, words), dtype=mx.uint32)
    scales = (mx.random.uniform(0.5, 1.5, (n, groups))).astype(mx.bfloat16)
    biases = (mx.random.uniform(-0.5, 0.5, (n, groups))).astype(mx.bfloat16)
    mx.eval(codes, scales, biases)
    return AffineWeight(codes, scales, biases, BITS, GROUP)


def _make_x(mx, rows, k, seed):
    mx.random.seed(seed)
    x = mx.random.normal((1, rows, k)).astype(mx.bfloat16)
    mx.eval(x)
    return x


def _run_case(mx, verify, name, n, k, rows, args):
    weight = _make_weight(mx, n, k, args.seed)
    x = _make_x(mx, rows, k, args.seed + 1)
    codes, scales, biases = weight.codes, weight.scales, weight.biases

    def stock():
        return mx.quantized_matmul(
            x, codes, scales, biases, bits=BITS, group_size=GROUP
        )

    def rowwise():
        return mx.concatenate(
            [
                mx.quantized_matmul(
                    x[:, i : i + 1], codes, scales, biases, bits=BITS, group_size=GROUP
                )
                for i in range(rows)
            ],
            axis=1,
        )

    def panel():
        return verify.affine_panel(x, weight, mode="auto")

    stock_out = stock()
    rowwise_out = rowwise()
    decisions = {}
    token = verify.active.set(decisions)
    try:
        panel_out = panel()
        mx.eval(panel_out)
    finally:
        verify.active.reset(token)
    mx.eval(stock_out, rowwise_out)
    panel_matches_rowwise = _same_bits(panel_out, rowwise_out, mx)
    stock_matches_rowwise = _same_bits(stock_out, rowwise_out, mx)
    signature = ("affine", rows, n, k, BITS, GROUP)
    qualified = decisions.get(signature)
    panel_path = ("kernel" if qualified is True else
                  "fallback" if qualified is False else "unsupported")

    arms = {"stock_multirow": stock, "rowwise": rowwise, "panel_kernel": panel}
    token = verify.active.set(decisions)
    try:
        for _ in range(args.warmup):
            for fn in arms.values():
                _timed(fn, mx)

        samples = {arm: [] for arm in arms}
        for trial in range(args.trials):
            order = list(arms)
            if trial % 2:
                order.reverse()
            for arm in order:
                samples[arm].append(_timed(arms[arm], mx))
    finally:
        verify.active.reset(token)

    weight_bytes = codes.nbytes + scales.nbytes + biases.nbytes
    result = {
        "projection": name,
        "n": n,
        "k": k,
        "rows": rows,
        "weight_mib": weight_bytes / 2**20,
        "panel_path": panel_path,
        "panel_qualified": qualified,
        "panel_matches_rowwise_bits": panel_matches_rowwise,
        "stock_matches_rowwise_bits": stock_matches_rowwise,
        "arms": {},
    }
    for arm, values in samples.items():
        median = statistics.median(values)
        result["arms"][arm] = {
            "median_ms": median,
            "p95_ms": _p95(values),
            "min_ms": min(values),
            "max_ms": max(values),
            # Weight bytes the arm must read per call, divided by its median time.
            "effective_gbps": weight_bytes / (median * 1e-3) / 1e9,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--projections", nargs="+", default=list(SHAPES))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--require-kernel", action="store_true",
                        help="Fail unless every case ran the Metal kernel (no fallback).")
    parser.add_argument("--json", type=Path, help="Write the full report here.")
    args = parser.parse_args()

    import mlx.core as mx

    from mlx_one.models.language.inkling2 import verify

    if mx.default_device() != mx.gpu:
        raise SystemExit("This benchmark needs the Metal GPU device.")

    report = {
        "device": mx.device_info(),
        "mlx_version": mx.__version__,
        "bits": BITS,
        "group_size": GROUP,
        "trials": args.trials,
        "warmup": args.warmup,
        "cases": [],
    }
    for name in args.projections:
        n, k = SHAPES[name]
        for rows in args.rows:
            case = _run_case(mx, verify, name, n, k, rows, args)
            report["cases"].append(case)
            arms = case["arms"]
            print(
                f"{name:20s} rows={rows}  "
                f"stock {arms['stock_multirow']['median_ms']:8.3f} ms  "
                f"rowwise {arms['rowwise']['median_ms']:8.3f} ms  "
                f"panel {arms['panel_kernel']['median_ms']:8.3f} ms  "
                f"panel/rowwise "
                f"{arms['rowwise']['median_ms'] / arms['panel_kernel']['median_ms']:5.2f}x  "
                f"kernel={'yes' if case['panel_path'] == 'kernel' else case['panel_path']}  "
                f"bits={'ok' if case['panel_matches_rowwise_bits'] else 'DIFF'}",
                flush=True,
            )

    if args.require_kernel:
        fell_back = [case for case in report["cases"] if case["panel_path"] != "kernel"]
        if fell_back:
            names = ", ".join(
                f"{case['projection']}@{case['rows']}rows={case['panel_path']}"
                for case in fell_back
            )
            raise SystemExit(f"Metal kernel did not run: {names}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.json}", flush=True)


if __name__ == "__main__":
    main()
