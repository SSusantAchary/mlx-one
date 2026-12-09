# Experimental SSD-backed expert streaming

This opt-in preview covers GPT-OSS-20B MXFP4/Q4. In a saved 2K
direct-engine run, the 25% budget reduced steady-state MLX active memory
from 11.32 GB to 3.70 GB and reproduced all 512 greedy tokens. Decode
fell from 34.74 to 4.17 tok/s. The 100% expert budget reached 34.79 tok/s.
These prototype measurements precede the preview integration. A fresh-process
loader matrix, process-footprint measurements, and matched HTTP/SSE parity
remain open.

## 1. Environment and revisions

| Item | Value |
| --- | --- |
| Host | MacBook Air M4, 32 GB unified memory |
| macOS / Python / MLX / MLX Metal | 15.8.3 / 3.12.11 / 0.32.2 / 0.32.2 |
| Prototype measurement base | `e3f846f` |
| Preview integration base | `4ec002a` |
| Checkpoint | `mlx-community/gpt-oss-20b-MXFP4-Q4` @ `f356f2747216d7e98fee755df25987459fc19089` |
| Precision | BF16 activations/KV; MXFP4 group-32 experts; affine Q4/Q8 nonexpert |
| Expert bytes | 13,236,480 bytes per expert; 10,165,616,640 bytes total (24 layers × 32 experts) |
| Workload | 2,048 input tokens, 512 requested output tokens, batch 1, greedy, no speculation, no prefix reuse |

## 2. Source audit

Reference checkouts are read-only under
the local `mlx-one-moe-references` checkout folder.

| Repo | Pinned commit | Files studied | Technique recorded |
| --- | --- | --- | --- |
| `streamlx` | `9e1af0ad8591c5687f7fdbdb6d0f9dc415b4551d` | `streamlx/pool.py`, `reader.py`, `stindex.py` | Preallocated slot tensors, id→slot LRU, fetch-on-miss, `gather_qmm` over relocated expert rows is bitwise-identical, `pread` byte-range reads, per-expert row ranges |
| `inferssd` | `5980ec03f7a39468f348fa97ce4c5862e598191e` | expert storage, bounded cache, I/O scheduling | Byte-bounded cache and storage scheduling |
| `smol-metal` | `7fb7f299219cfdbf5b1866482479526c7242caf6` | `src/core/expert_cache.h` | RAM+SSD expert cache, slot map, LRU/LFU, Metal buffers |
| `mlx` | `1be94d8475a4c2f5f5320b8fa0586137551dd009` | `gather_qmm`, quantized kernels | Packed MXFP4 gather and buffer ownership |

## 3. Implementation

- `src/mlx_one/mlxboost/expert_index.py`
  - Header-only safetensors index. For every `(layer, expert, projection,
    component)` it records the shard, absolute byte offset, byte length, shape,
    and dtype.
  - Validates checkpoint file sizes and the expert count; rejects truncated
    reads and missing tensors.
  - `read()` uses `os.pread` for a single positioned read per tensor.
- `src/mlx_one/mlxboost/expert_cache.py`
  - Per-layer byte-bounded LRU with preallocated stacked slot tensors
    `(slots, outputs, packed_inputs)` for weight, scales, and bias.
  - A miss reads one expert and copies it into a free slot. The forward runs
    the stock `gather_qmm` directly over the stacked slots with remapped router
    indices, so no per-call `mx.stack` copy is needed.
  - Slots stay leased until the layer output is evaluated; eviction only
    touches unleased slots.
  - When a forward selects more unique experts than the budget holds
    (restricted-budget prefill), the layer falls back to a temporary stack of
    direct reads, which is the staging buffer charged by admission.
  - `enable_expert_streaming()` replaces every layer's `SelectedExperts` and
    frees the resident expert weights.
- `benchmarks/gptoss20b_ssd_streaming.py`
  - Runs the resident reference, then the same loaded model at 100/75/50/25%
    expert-byte budgets.
  - Compares token IDs, final logits, selected-layer hidden states, and
    all-layer KV; records TTFT, decode tok/s, peak/active memory, swap delta,
    demand bytes, byte-weighted hit rate, and I/O stall time.

## 4. 2K qualification

Same loaded process, 2,048 input tokens, 512 greedy output tokens, batch 1,
prefill chunk 512. The resident reference runs first; the same model then
replaces every layer's experts with the streaming cache at each budget.

| Budget | TTFT | Decode tok/s | Peak active | Active | Cache bytes | Slots/layer | Misses | Demand bytes | Hit rate | I/O stall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Resident | 29.23 s | 33.93 | 11.77 GB | 11.32 GB | — | — | — | — | — | — |
| 100% | 37.32 s | 8.96 | 11.65 GB | 11.32 GB | 10.17 GB | 32 | 723 | 9.57 GB | 98.6% | 4.34 s |
| 75% | 46.65 s | 8.52 | 9.74 GB | 8.78 GB | 7.62 GB | 24 | 2,091 | 27.68 GB | 95.9% | 8.15 s |
| 50% | 46.64 s | 5.94 | 7.19 GB | 6.24 GB | 5.08 GB | 16 | 11,211 | 148.39 GB | 78.1% | 28.73 s |
| 25% | 39.28 s | 4.18 | 4.65 GB | 3.70 GB | 2.54 GB | 8 | 26,084 | 345.26 GB | 49.0% | 53.95 s |

Correctness: every budget is bitwise-identical to the resident reference —
identical 512-token IDs, final logits `max_abs = 0.0`, selected-layer hidden
states `max_abs = 0.0`, and all 24 KV layers `max_abs = 0.0`.

Memory: the 25% budget reduces active memory from 11.32 GB to 3.70 GB
(7.62 GB, 67% lower); 50% reduces to 6.24 GB (45% lower); 75% reduces to
8.78 GB (22% lower). The 100% budget keeps the full expert set resident and is
the correctness baseline.

I/O: the 100% budget reads 9.57 GB, less than the 10.17 GB total expert bytes,
so each expert is read at most once and there are no repeated reads after the
first pass. Restricted budgets re-read evicted experts during prefill: 27.68 GB
at 75%, 148.39 GB at 50%, and 345.26 GB at 25%. The byte-weighted hit rate
falls from 98.6% to 49.0% as the budget shrinks.

Cost: decode falls from 33.93 tok/s to 8.96/8.52/5.94/4.18 tok/s and TTFT rises
from 29.23 s to 37.32/46.65/46.64/39.28 s. The dominant cost is the per-layer
`mx.eval` lease boundary (24 synchronizations per token) plus the restricted
budget's prefill re-reads. The preallocated stacked slot tensors avoid the
per-call `mx.stack` copy; the earlier temporary-stack implementation measured
4.94 tok/s at 100% and 3.99 tok/s at 25%.

## 5. Serving and restart regressions

### 5.1 HTTP/SSE with the SSD opt-in

Server:

```bash
PYTHONPATH=$PWD/src mlx-one \
  serve "$GPTOSS_MODEL_PATH" \
  --revision f356f2747216d7e98fee755df25987459fc19089 --alias gpt-oss-20b \
  --inference-mode reference_dense \
  --mlxboost-gptoss-expert-streaming-budget-mib 2541 \
  --port 8099 --parallel 1 --prefix-cache-mib 0 \
  --max-prefill-tokens 2048 --context-length 4096
```

A streamed `/v1/chat/completions` request with a 2,040-token prompt and 16
output tokens completed:

- prompt eval 37.31 s / 2,107 tokens (56.48 tok/s)
- decode 4.42 tok/s, 16 tokens
- total 40.82 s, `finish = length`, `prefix reused = 0`
- MLX active 3.62 GB (the 25% budget footprint)
- 13 SSE chunks delivered; the first 16 tokens were reasoning tokens, so the
  visible content was empty at that budget.

This HTTP/SSE smoke demonstrates request completion. The direct-engine
matrix provides the output comparison against the resident reference.

### 5.2 R4 SSD prefix-cache restart

`scripts/qualification/ssd_prefix_restart.py` (Qwen2.5-0.5B, 129 tokens,
64 MiB budget) passed:

```json
{"passed": true, "restart_hits": 1, "restart_misses": 1,
 "reused_tokens": 128, "storage_tier": "ssd",
 "restore_latency_ms": 28.8, "stored_disk_bytes": 1608393}
```

The default resident serving path is unchanged: the new flag defaults to 0 and
the streaming replacement only runs when the budget is positive. A default
resident server (no streaming flag) served a short request at 1.17 s TTFT,
26.70 tok/s decode, and 11.19 GB MLX active, confirming the resident path still
passes.

## 6. Reproduction commands

Run from the repository root in the project environment. Set
`GPTOSS_MODEL_PATH` to the pinned local checkpoint directory. The matrix
harness takes a checkpoint identity JSON with the Hub repo ID, revision,
and SHA-256 for each checkpoint file. Use a fresh output path for each run.

2K qualification:

```bash
PYTHONPATH=$PWD/src python \
  benchmarks/gptoss20b_ssd_streaming.py \
  --model "$GPTOSS_MODEL_PATH" \
  --identity local/gptoss20b/checkpoint-q4.json \
  --prompt-length 2048 --output-tokens 512 --prefill-chunk 512 \
  --budgets 1.0 0.75 0.5 0.25 \
  --output local/gptoss20b/ssd-streaming-2k-optimized.json
```

R4 restart:

```bash
PYTHONPATH=$PWD/src python \
  scripts/qualification/ssd_prefix_restart.py \
  --directory local/qualification/ssd-restart \
  --output local/qualification/ssd-prefix-restart-stage-a.json
```

Tests:

```bash
MLX_ONE_RUN_MLX_TESTS=1 PYTHONPATH=$PWD/src python \
  -m pytest tests/mlxboost/test_expert_streaming.py -q -o addopts=""
```

## 8. Resident fast path and safety fixes

### 8.1 Fully resident path (StreamLX technique 1)

When every expert fits, `enable_expert_streaming` now prefetches all experts
once and freezes the slot map to the identity. `StreamingExperts.__call__`
gathers `slot_table[indices]` on the GPU and runs the stock `gather_qmm` over
the stacked slots. There is no `np.array(indices)` host readback, no lease, and
no per-layer `mx.eval`, so the step stays lazy like the resident path.

| Budget | TTFT | Decode tok/s | Active | Misses | Demand | Hit bytes | Stall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| Resident | 29.00 s | 34.74 | 11.32 GB | — | — | — | — |
| 100% (fast path) | 28.24 s | **34.79** | 11.32 GB | 768 (prefetch) | 10.17 GB | 0 | 4.27 s |
| 75% | 34.49 s | 6.91 | 8.78 GB | 2,091 | 27.68 GB | 649.86 GB | 7.96 s |
| 50% | 34.61 s | 5.64 | 6.24 GB | 11,211 | 148.39 GB | 529.14 GB | 28.43 s |
| 25% | 33.86 s | 4.17 | 3.70 GB | 26,084 | 345.26 GB | 332.28 GB | 52.00 s |

The 100% budget now matches the resident baseline (34.79 vs 34.74 tok/s,
28.24 vs 29.00 s TTFT) with bitwise-identical token IDs, logits, hidden states,
and all 24 KV layers. The prefetch reads each expert once (768 misses,
10.17 GB) and the generation reads nothing, so there are zero repeated expert
reads after warmup. The restricted budgets still use the miss path and remain
I/O-bound.

### 8.2 Safety fixes

- **Exception-safe leases:** the miss path releases every acquired slot in a
  `finally` block, so a read or evaluation failure cannot leave a slot
  permanently leased. `test_lease_released_after_read_failure` injects a
  second-expert read failure and asserts the lease set is empty.
- **Slot publication:** `allocate()` fills every component before publishing
  the expert-to-slot mapping. A failed fill returns the slot to the free list
  and never becomes a hit; `test_failed_fill_is_not_a_hit` injects a bad scales
  assignment and verifies the retry reads again.
- **Readiness flag:** `fully_resident` is no longer enough to enter the fast
  path. `ready` is set only after `prefetch_all()` succeeds, `ensure_ready()`
  runs for every budget, and slots are capped at the expert count. This
  prevents `--budgets 0.5 1.0` from routing the 100% run into zero-filled slots.
- **Loader integration:** `load_text_model(expert_streaming_budget_bytes=...)`
  builds the `StreamingExperts` during model construction and skips the expert
  tensors in the checkpoint read. The expert weights never enter the resident
  allocation. At the 25% budget the startup active/peak is **3.56 GB** versus
  **11.32 GB** resident (`results/ssd-loader-startup-25pct.json`).
- **Staging admission:** the fallback checks `2 * unique * expert_bytes`
  against `staging_bytes` before reading and raises `ExpertCacheError` if the
  live set cannot fit. The constructor rejects a staging budget below the
  worst-case fallback live set.
- **Startup validation:** `ExpertIndex` rejects tensor ranges outside the shard
  at construction (`test_expert_index_rejects_truncated_shard`). The CLI
  rejects expert streaming combined with GPT-OSS prefill sort or MLX-LM MoE.
- **TTFT boundary:** the harness now stops the TTFT timer after the first-token
  selection, not before it.
- **Phase-level counters:** `ExpertCache.reset_stats()` and the harness record
  separate prefill and decode demand/miss/stall counters.

## 9. Startup admission, contract validation, and C++ reader

### 9.1 Startup admission

`_check_streaming_memory` runs before any slot allocation and charges
`2 * nonexpert_bytes + cache_bytes + staging_bytes` against the detected Metal
headroom. The nonexpert bytes are charged twice because the loader holds the
tensors once while the model copies them. `test_streaming_memory_admission`
shows a 6 GiB limit that fits the streamed plan but rejects the 11.18 GB
resident checkpoint, and a 4 GiB limit that rejects the streamed plan before
allocation.

### 9.2 Checkpoint contract and file ownership

`ExpertIndex._validate_contract` requires every configured layer and expert to
have gate/up/down weight, scales, and bias with the MXFP4 layout: U32 packed
weights, U8 scales, BF16 biases, and the exact `(outputs, inputs/8)`,
`(outputs, inputs/32)`, `(outputs,)` shapes. Tests cover a missing layer, a
wrong bias dtype, and a truncated shard. `_build` closes every opened shard
descriptor on failure, and `close()`/`__del__` release them on model teardown.

### 9.3 C++ reader

`native/_build/reader.cpp` adds a bounded concurrent positioned-read batch:
one native call per expert, `pread` per component on the index's cached shard
descriptors, a bounded set of workers per call, and a short-read error raised
after all workers stop. `bindings.cpp` exposes `read_batch(fds, offsets, nbytes, workers)`.
`ExpertCache` uses the Python `os.pread` path by default and the native reader
with `MLX_ONE_EXPERT_READER=native`. The reader returns host bytes; the MLX copy
into the stacked slot remains the staging cost.

One earlier A/B per mode and budget used the same prompt, checkpoint, and
cache settings. The receipts predate the preview loader fix and effective
reader field.

| Budget | Python decode | Native decode | Python decode stall | Native decode stall |
|---:|---:|---:|---:|---:|
| 50% | **5.64 tok/s** | 5.12 tok/s | **21.61 s** | 33.29 s |
| 25% | **4.09 tok/s** | 3.62 tok/s | **45.17 s** | 64.92 s |

The staged C++ prototype was slower at both budgets. Its thread creation
and host copies are candidates for separate profiling. Python is the
preview default. Explicit native selection requires an MLXBoost binary
that exports `read_batch` and reports its backend in the cache stats.

Phase breakdown at 50%: decode demand 121.15 GB, 9,153 misses, 21.61 s stall
out of ~91 s decode. At 25%: decode demand 317.05 GB, 23,953 misses, 45.17 s
stall out of ~125 s decode. These are logical checkpoint read bytes and
include reads that may be served by the OS page cache. Remaining time
includes routing synchronization, slot assignment, and GPU compute.

## 10. Remaining qualification

- Repeat the 2K matrix through the loader-integrated path in fresh processes.
  Capture startup-through-generation process footprint, peak MLX memory,
  and swap separately.
- Verify zero expert reads in two warm requests at 100% residency.
- Compare matched resident and streamed HTTP/SSE output, then rerun the R4
  prefix-cache restart regression on the preview branch.
- Profile router waits, slot copies, GPU compute, and effective read waits at
  restricted budgets before evaluating async prefetch or Metal I/O.
