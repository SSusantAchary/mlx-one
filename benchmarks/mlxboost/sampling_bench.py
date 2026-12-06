"""Benchmark the opt-in native sampler against the reference NumPy path.

Reports warm per-call throughput, p95 inter-token latency, and seeded output
parity for FP32 and real MLX BF16 softmax output, with and without top-k. The
sampler-only section isolates ranking/CDF work; the select_token section
includes the MLX softmax and evaluation that run for every token.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

NEUMAIER = sys.version_info >= (3, 12)


def _percentile(samples, fraction):
    ordered = sorted(samples)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def _profile(call, *, warmup, trials):
    for _ in range(warmup):
        call()
    samples = []
    for _ in range(trials):
        started = time.perf_counter()
        call()
        samples.append((time.perf_counter() - started) * 1000.0)
    mean = statistics.mean(samples)
    return {
        "trials": trials,
        "warmup": warmup,
        "mean_ms": mean,
        "median_ms": statistics.median(samples),
        "p95_ms": _percentile(samples, 0.95),
        "tokens_per_second": 1000.0 / mean if mean > 0 else 0.0,
    }


def _fp32_distribution(vocab, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 2.0, vocab).astype(np.float32)
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    return probabilities.astype(np.float32)


def _bf16_distribution(vocab, seed):
    """Real MLX BF16 softmax output exported to FP32, as select_token sees it."""
    import mlx.core as mx

    mx.random.seed(seed)
    logits = mx.random.normal((vocab,)).astype(mx.bfloat16)
    probabilities = mx.softmax(logits, axis=-1).astype(mx.float32)
    mx.eval(probabilities)
    return probabilities


def _low_bits_zero(array):
    import numpy as np

    bits = np.asarray(array).view(np.uint32)
    return bool(np.all((bits & 0xFFFF) == 0))


def _parity(module, values, options, seeds):
    import mlx.core as mx

    from mlx_one.text.sampling import _sample_probabilities

    array = mx.array(values, dtype=mx.float32)
    mismatches = []
    for seed in seeds:
        reference_rng = random.Random(seed)
        native_rng = random.Random(seed)
        expected = _sample_probabilities(values, options, reference_rng)
        actual = int(
            module.sample_top_k_top_p(
                array,
                options.top_k or 0,
                options.top_p,
                native_rng.random(),
                NEUMAIER,
            )
        )
        if expected != actual or reference_rng.getstate() != native_rng.getstate():
            mismatches.append({"seed": seed, "reference": expected, "native": actual})
    return {"seeds": len(seeds), "mismatches": mismatches, "passed": not mismatches}


def _case(module, values, array, options, *, warmup, trials):
    from mlx_one.text.sampling import _sample_probabilities

    reference_rng = random.Random(0)
    native_rng = random.Random(0)
    reference = _profile(
        lambda: _sample_probabilities(values, options, reference_rng),
        warmup=warmup,
        trials=trials,
    )
    native = _profile(
        lambda: module.sample_top_k_top_p(
            array,
            options.top_k or 0,
            options.top_p,
            native_rng.random(),
            NEUMAIER,
        ),
        warmup=warmup,
        trials=trials,
    )
    return {
        "reference": reference,
        "native": native,
        "speedup": reference["mean_ms"] / native["mean_ms"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--vocab", type=int, default=201088)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()

    import mlx.core as mx
    import numpy as np

    from mlx_one.mlxboost.native import _extension_or_none
    from mlx_one.text.sampling import select_token
    from mlx_one.text.schemas import TextGenerationOptions

    module = _extension_or_none()
    if module is None:
        raise SystemExit("native sampler unavailable on this host")

    top_k_options = TextGenerationOptions(
        temperature=0.7, top_k=args.top_k, top_p=args.top_p, seed=0
    )
    full_options = TextGenerationOptions(
        temperature=0.7, top_k=None, top_p=args.top_p, seed=0
    )

    fp32_values = _fp32_distribution(args.vocab, 0)
    fp32_array = mx.array(fp32_values, dtype=mx.float32)
    bf16_array = _bf16_distribution(args.vocab, 1)
    bf16_values = np.asarray(bf16_array)

    cases = {
        "fp32_top_k": _case(
            module, fp32_values, fp32_array, top_k_options,
            warmup=args.warmup, trials=args.trials,
        ),
        "fp32_full_sort": _case(
            module, fp32_values, fp32_array, full_options,
            warmup=args.warmup, trials=args.trials,
        ),
        "bf16_top_k": _case(
            module, bf16_values, bf16_array, top_k_options,
            warmup=args.warmup, trials=args.trials,
        ),
        "bf16_full_sort": _case(
            module, bf16_values, bf16_array, full_options,
            warmup=args.warmup, trials=args.trials,
        ),
    }

    logits = mx.array(
        np.random.default_rng(2).normal(0, 2, args.vocab).astype(np.float32)
    )
    mx.eval(logits)
    reference_rng = random.Random(0)
    native_rng = random.Random(0)
    os.environ["MLX_ONE_NATIVE_SAMPLER"] = "0"
    reference_select = _profile(
        lambda: select_token(logits, top_k_options, reference_rng),
        warmup=args.warmup,
        trials=args.trials,
    )
    os.environ["MLX_ONE_NATIVE_SAMPLER"] = "1"
    native_select = _profile(
        lambda: select_token(logits, top_k_options, native_rng),
        warmup=args.warmup,
        trials=args.trials,
    )
    os.environ.pop("MLX_ONE_NATIVE_SAMPLER", None)

    parity = {
        "fp32_top_k": _parity(module, fp32_values, top_k_options, range(args.seeds)),
        "fp32_full_sort": _parity(module, fp32_values, full_options, range(args.seeds)),
        "bf16_top_k": _parity(module, bf16_values, top_k_options, range(args.seeds)),
        "bf16_full_sort": _parity(module, bf16_values, full_options, range(args.seeds)),
    }

    report = {
        "vocab": args.vocab,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "bf16_low_bits_zero": _low_bits_zero(bf16_array),
        "sampler_only": cases,
        "select_token": {
            "reference": reference_select,
            "native": native_select,
            "speedup": reference_select["mean_ms"] / native_select["mean_ms"],
        },
        "seeded_parity": parity,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "sampling-native.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
