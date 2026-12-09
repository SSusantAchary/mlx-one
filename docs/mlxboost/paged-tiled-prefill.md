# Opt-in FP16 tiled paged prefill

This work package adds opt-in FP16 tiled paged prefill and measures it with
Qwen2.5-0.5B shapes at 512 and 2048 context for p1 and p2.

## What changed

- `src/mlx_one/engine/paged_attention.py`
  - New `tiled_kernel_source` / `_tiled_kernel` Metal path, selected by
    `MLX_ONE_PAGED_TILED_PREFILL=1`.
  - One threadgroup owns up to four queries for one `(row, head)`. It stages
    one KV token at a time for reuse across the active query SIMD groups.
  - Softmax state (`m`, `l`) and the value accumulator stay in FP32 registers.
  - Threadgroup scratch is `2 * head_dim * sizeof(float)` bytes (512 B at
    head_dim 64, 2 KiB at head_dim 256), independent of context length.
  - The dot reduction reproduces the serial kernel's
    `dot[d] += dot[d + s]` tree with an explicit
    `simd_shuffle_xor` sequence (16, 8, 4, 2, 1). Finite-input fixtures match
    the serial path bitwise for head dims 64, 128, and 256.
  - Each tile finds the largest active query position and each query excludes
    masked keys and values before merging them into its result.
  - Tiled dispatch requires FP16 queries, unquantized FP16 KV on every row, a
    supported head dimension, and several query tokens. Other calls use the
    existing dispatch, including page-parallel decode where supported.
- `scripts/qualification/qwen25_batching_matrix.sh`
  - Passes `--parity-prefix-chars "$PARITY_PREFIX_CHARS"`. The default compares
    32 characters. Set `PARITY_PREFIX_CHARS=0` for full-output qualification.
- `tests/test_paged_tiled_prefill.py`
  - Tests the binding limit, ragged and partial pages, shared prefixes, exact
    finite-input parity, non-monotonic positions, masked non-finite values,
    and fallback for unqualified storage and query formats.
- `benchmarks/mlxboost/paged_tiled_prefill.py`
  - Kernel-level serial-vs-tiled timing and MLX peak-memory comparison.

## Exact commands

Kernel microbenchmark with five runs per configuration

```bash
cd /Users/susant-achary/dev_work/git_codes/c_base/mlx-one-paged-tiled
PYTHONPATH=$PWD/src ../mlx-one/.venv/bin/python benchmarks/mlxboost/paged_tiled_prefill.py \
  --contexts 512 2048 --parallels 1 2 --runs 5 --output local/paged-tiled-precommit-microbenchmark.json
```

Full-model qualification (three-run matrix, full greedy parity, prefix cache
disabled, `PARITY_PREFIX_CHARS=0`)

```bash
cd /Users/susant-achary/dev_work/git_codes/c_base/mlx-one-paged-tiled
PYTHON=/Users/susant-achary/dev_work/git_codes/c_base/mlx-one/.venv/bin/python \
MLX_ONE=/Users/susant-achary/dev_work/git_codes/c_base/mlx-one/.venv/bin/mlx-one \
MODEL=Qwen/Qwen2.5-0.5B CONTEXTS=512,2048 PARALLELS="1 2" RUNS=3 \
MAX_NEW_TOKENS=32 PREFIX_CACHE_MIB=0 PARITY_PREFIX_CHARS=0 \
WORKLOADS=independent INFERENCE_MODE=paged PORT=8898 \
OUT=$PWD/local/qual-baseline-rerun MLX_ONE_PAGED_TILED_PREFILL=0 \
bash scripts/qualification/qwen25_batching_matrix.sh

PYTHON=/Users/susant-achary/dev_work/git_codes/c_base/mlx-one/.venv/bin/python \
MLX_ONE=/Users/susant-achary/dev_work/git_codes/c_base/mlx-one/.venv/bin/mlx-one \
MODEL=Qwen/Qwen2.5-0.5B CONTEXTS=512,2048 PARALLELS="1 2" RUNS=3 \
MAX_NEW_TOKENS=32 PREFIX_CACHE_MIB=0 PARITY_PREFIX_CHARS=0 \
WORKLOADS=independent INFERENCE_MODE=paged PORT=8898 \
OUT=$PWD/local/qual-tiled-rerun MLX_ONE_PAGED_TILED_PREFILL=1 \
bash scripts/qualification/qwen25_batching_matrix.sh
```

Focused tests

```bash
MLX_ONE_RUN_MLX_TESTS=1 PYTHONPATH=$PWD/src ../mlx-one/.venv/bin/python \
  -m pytest -q -o addopts="" tests/test_paged_tiled_prefill.py \
  tests/test_paged_hybrid.py tests/test_paged_architectures_native.py \
  -k 'not native_hybrid_actor_batched_service'
MLX_ONE_RUN_MLX_TESTS=1 PYTHONPATH=$PWD/src ../mlx-one/.venv/bin/python \
  -m pytest -q -o addopts="" tests/test_metal_remaining.py -k paged
```

## Kernel microbenchmark

Qwen2.5-0.5B attention shape: `head_dim=64`, `heads=14`, `kv_heads=2`,
`page_tokens=32`. The December 8 rerun covers the corrected kernel and measures
synchronized `paged_attention` wall time, including page-table preparation
and merge. Peak bytes report MLX allocation in the synthetic benchmark process.

| Context | Parallel | Serial median | Tiled median | Speedup | Peak bytes (serial/tiled) | Checksum equal |
|---:|---:|---:|---:|---:|---:|---|
| 512 | 1 | 9.038 ms | 4.822 ms | 1.87x | 7,703,060 / 7,703,060 | yes |
| 512 | 2 | 16.759 ms | 5.667 ms | 2.96x | 15,389,472 / 15,389,472 | yes |
| 2048 | 1 | 131.517 ms | 37.494 ms | 3.51x | 42,788,144 / 42,788,144 | yes |
| 2048 | 2 | 260.904 ms | 75.980 ms | 3.43x | 92,784,932 / 85,576,000 | yes |

The tiled kernel uses 512 B of threadgroup scratch at head_dim 64.

## Original full-model results

`Qwen/Qwen2.5-0.5B` revision `060db6499f32faf8b98477b0a26969ef7d8b9987`,
FP16 execution and KV, `page_tokens=32`, prefix cache disabled, 32 output
tokens, three runs. These measurements precede the review fixes. Attention
time is the sum of synchronized dispatch wall time over prefill and decode
within each run. The table reports the median of each metric across runs.

| Parallel | Context | TTFT p50 (serial → tiled) | Prefill (serial → tiled) | Attention (serial → tiled) | Identical responses |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 3786.8 → 3381.3 ms (-10.7%) | 2643.8 → 2159.9 ms (-18.3%) | 1685.3 → 1262.0 ms (-25.1%) | 6/6 |
| 1 | 2048 | 11711.4 → 8612.3 ms (-26.5%) | 12700.6 → 8802.7 ms (-30.7%) | 8485.2 → 4692.6 ms (-44.7%) | 6/6 |
| 2 | 512 | 7879.0 → 7326.1 ms (-7.0%) | 5049.3 → 4674.3 ms (-7.4%) | 7302.6 → 6694.5 ms (-8.3%) | 12/12 |
| 2 | 2048 | 27266.9 → 21595.0 ms (-20.8%) | 24505.1 → 17338.6 ms (-29.2%) | 33446.3 → 26223.2 ms (-21.6%) | 12/12 |

Both variants recorded the same prefill transient reservation peaks of
483,852,288 B (p1/512), 527,892,480 B (p1/2048), 997,064,704 B (p2/512), and
1,085,145,088 B (p2/2048).

All 36 generated responses are byte-identical between the serial and tiled
paths. Both paged paths diverge from `reference_dense` at 512/p1. Full-output
parity against the dense reference passes at 2048/p1, 512/p2, and 2048/p2.

## Post-review output check

The corrected kernel reproduced all 36 complete greedy responses from the
original serial run. At p1, 12/12 matched. At p2, 24/24 matched. The comparison
used context length, run, and request ID. The original serial receipts are in
`local/qual-baseline/`, and the revised tiled receipts are in
`local/qual-tiled-precommit-bounded/`.

The default server failed cache admission during warmup on this host. The
output check used `--no-warmup --no-memory-pressure --kv-cache-budget-mib 2048`.
Gate C and full-model performance still need a paired run under the same
server settings.

## Tests

- 128 tests passed across tiled prefill, paged hybrid, and native paged
  architectures. Four actor service timeout cases were excluded. A
  representative timeout also reproduces on the parent commit and with the
  flag off on this branch.
- Both Metal paged-decode tests passed.
- The harness passed a dry run with the default `32` and explicit `0`.
- Ruff and `git diff --check` passed.

## Remaining blockers

- The p1 baseline has no batched decode. Repeatable throughput fails at both
  contexts, the dense-reference parity check fails at 512, and the latency
  budget fails at 2048.
- The saved p2 Gate C checks fail fairness, latency, and repeatable throughput
  at both contexts.
