# Continuous batching: p4 parity reproduction and native KV scatter

## Scope

First delivery for the continuous-batching work package on `Qwen/Qwen2.5-0.5B`
(revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, FP16 weights, FP16 KV,
`experimental_dense_batch`). The original Hub checkpoint was downloaded at the
pinned revision; the local calibration copies were not used.

## 1. p4 mismatch reproduction

Command (from the isolated worktree):

```bash
PARITY_PREFIX_CHARS=0 PARALLELS="1 2 4" MAX_NEW_TOKENS=128 \
  bash scripts/qualification/qwen25_batching_matrix.sh
```

Before the fix, p4 failed full-output parity on `2048:mixed:2:request-07` at
character 64: the reference emitted `<p>The project identifier is...` while the
batched path emitted `<h1>Project Identifier</h1>...`. Tokenizing both responses
put the first divergent token at index 16 (`7926` vs `9969`).

Teacher-forcing the exact batch at that step (`history_lengths =
[2068, 561, 2067, 561]`) showed:

- the independent and batched logits differed by at most `0.03125` in FP16;
- the top-two logits were tied (`18.15625` vs `18.15625`), so any drift breaks
  the tie;
- the first layer that differed was layer 1 (`max_abs_diff = 0.000244`), and
  layer 0 was bitwise identical;
- inside layer 0, the raw `q_proj`/`k_proj`/`v_proj` outputs were bitwise
  identical, but the post-RoPE `q_proj` differed by `0.00001526`.

The root cause was the RoPE dispatch: the independent path used the native
`mx.fast.rope` kernel (`position_ids is None`), while the batched path passed
explicit `position_ids` and fell back to the manual `apply_rope` arithmetic.
The two paths differ by up to `6.1e-5` in FP16, which was enough to break the
tie.

## 2. Smallest numerical fix

`apply_rope` now accepts `contiguous_positions` and uses `mx.fast.rope` with a
per-row vector `offset=position_ids[:, 0]` when the positions are contiguous
per row (decode always; prefill when the adapter marks the batch contiguous).
The dense, paged, and hybrid runners opt in for the contiguous positions they
generate. `NativeModelAdapter.forward` applies that policy for the duration of
the call. Explicit non-contiguous positions keep the manual path.

The staging path also now defers scatter evaluation to one batch-wide
`commit_evaluated` evaluation, and `QuantizedKVCache._append_array` allocates
minimal capacity without a concatenate temporary.

## 3. Native C++ batch descriptor and Metal KV scatter

New native files under `src/mlx_one/mlxboost/native/_build/`:

- `kv_scatter.h` / `kv_scatter.cpp`: `BatchDescriptor` (row indices, logical
  positions, valid lengths, destination offsets, request generations, layer
  count, KV heads, head dim, packed width, history), C++ validation, and the
  `KvScatter` MLX primitive.
- `kv_scatter.metal`: `mlxboost_kv_scatter_f16` / `mlxboost_kv_scatter_f32`,
  which copies only the new KV rows from the packed delta into the destination
  cache tail on the MLX execution stream.
- `bindings.cpp` exposes `BatchDescriptor`, `validate_batch_descriptor`, and
  `kv_scatter`.

The Python runner uses the native path only when
`MLX_ONE_APPEND_ONLY_SCATTER=1` and `MLX_ONE_NATIVE_KV_SCATTER=1` and every row
is append-only eligible (existing capacity covers the new tokens). The
native path evaluates independent tail snapshots together with the forward
logits before scatter. It restores the snapshots after a failed commit or for
any row skipped at commit. Full-history scatter is the default. The trace records `scatter_mode =
native-metal-append`, `history_scatter_bytes = 0`, and the delta payload.

## 4. Receipts

See `docs/mlxboost/continuous-batching-p4-parity-results.json` for hashes and
per-run metrics. The receipts predate the rollback and explicit-position fixes.
The Gate C check compared complete decoded response text.

| Run | p2 gate | p4 gate | p4 parity | p4 target tok/s | p4 reference tok/s |
|---|---|---|---|---|---|
| Before | failed | failed | 1 mismatch | ~48.8 | ~36.1 |
| RoPE fix | passed | failed (TTFT budget) | 0 mismatches | ~48.8 | ~36.1 |
| Native scatter | passed | passed | 0 mismatches | ~77.6 | ~45.4 |

The saved native-scatter runs measured TTFT p95 of `7.9-8.1 s` and decode gap
p95 of `44.9-45.9 ms`. For decode steps with exactly four rows, the three run
medians were `0.66-0.67 ms` for `commit_time_ms` and `0.79-0.81 ms` for
`stage_sync_time_ms`. The staging sync includes evaluation of the native
scatter and compact logits. A paired run with Python append-only scatter is
needed to isolate the Metal kernel's contribution.

## 5. Tests

```bash
pytest -q tests/test_dense_batching.py tests/test_state_transactions.py \
  tests/test_paged_tiled_prefill.py tests/test_paged_hybrid.py tests/test_gate_d_quality.py
MLXBOOST_PHASE0_GPU_TESTS=1 pytest -q tests/native/test_gpu.py
MLX_ONE_RUN_MLX_TESTS=1 pytest -q tests/test_runtime_causal_native.py \
  tests/models/test_new_language_native.py -k "qwen2 or rope or native_kv_scatter"
```

## Open gates

- p1 is the single-request latency baseline and is expected to fail
  `actual_batched_decode`.
- The p4 TTFT budget is sensitive to host background load; the native-scatter
  run passed.
- Paged KV Gate C paired pass, KV compression Gate D, and speculative
  decoding/MTP are not part of this delivery.
