#!/usr/bin/env bash
# Qwen2.5 continuous-batching qualification matrix (concurrency 1/2/4).
#
# For each parallel value this script:
#   1. starts a reference_dense server with the same slot count,
#   2. records the reference receipt and greedy parity outputs,
#   3. restarts with the selected target mode (default experimental_dense_batch),
#   4. evaluates Gate C against the reference and parity files.
#
# The reference receipt is per parallel value because Gate C requires matching
# slots.  Override MODEL/REVISION/PARALLELS/OUT from the environment.  Set
# CANCELLATION=1 to add a separate cancellation pass with its own receipts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
MLX_ONE="${MLX_ONE:-$ROOT/.venv/bin/mlx-one}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B}"
REVISION="${REVISION:-060db6499f32faf8b98477b0a26969ef7d8b9987}"
PORT="${PORT:-8888}"
OUT="${OUT:-$ROOT/local/qualification/qwen25-batching}"
CONTEXTS="${CONTEXTS:-2048}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
RUNS="${RUNS:-3}"
TTFT_BUDGET_MS="${TTFT_BUDGET_MS:-12000}"
DECODE_GAP_BUDGET_MS="${DECODE_GAP_BUDGET_MS:-200}"
# 0 compares the full greedy output instead of a prefix.
PARITY_PREFIX_CHARS="${PARITY_PREFIX_CHARS:-32}"
PARALLELS="${PARALLELS:-1 2 4}"
# Two clients per slot forces queuing so the actor actually batches decode steps;
# with one client per slot the staggered mixed workload never overlaps.
CLIENT_MULTIPLIER="${CLIENT_MULTIPLIER:-2}"
INFERENCE_MODE="${INFERENCE_MODE:-experimental_dense_batch}"
CACHE_TYPE="${CACHE_TYPE:-f16}"
# Set PREFIX_CACHE_MIB=0 for the bounded-prefix control that isolates
# retention costs from attention costs.
PREFIX_CACHE_MIB="${PREFIX_CACHE_MIB:-512}"
PROMPT_STYLE="${PROMPT_STYLE:-synthetic}"
PROMPT_TEXT="${PROMPT_TEXT:-What is 2+2? Answer with one number.}"
WORKLOADS="${WORKLOADS:-mixed}"
# Run the cancellation workload as a separate pass so its receipts never mix
# with the measured mixed workload.
CANCELLATION="${CANCELLATION:-0}"

mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src"

SERVER_PID=""

wait_ready() {
  local url="http://127.0.0.1:${PORT}/v1/runtime"
  for _ in $(seq 1 300); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.2
  done
  echo "server did not become ready at $url" >&2
  return 1
}

run_server() {
  local mode="$1" parallel="$2" log="$3"
  "$MLX_ONE" serve "$MODEL" \
    --revision "$REVISION" \
    --inference-mode "$mode" \
    --parallel "$parallel" \
    --prefix-cache-mib "$PREFIX_CACHE_MIB" \
    --cache-type-k "$CACHE_TYPE" --cache-type-v "$CACHE_TYPE" \
    --execution-dtype float16 \
    --port "$PORT" \
    --offline \
    >"$log" 2>&1 &
  SERVER_PID=$!
  wait_ready
}

stop_server() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}

trap stop_server EXIT

run_workload() {
  local workload="$1" suffix="$2"
  for parallel in $PARALLELS; do
    clients=$((parallel * CLIENT_MULTIPLIER))
    reference="$OUT/reference-p${parallel}${suffix}.json"
    parity="$OUT/parity-p${parallel}${suffix}.json"
    target="$OUT/target-p${parallel}${suffix}.json"

    echo "== reference_dense parallel=$parallel clients=$clients workload=$workload =="
    run_server reference_dense "$parallel" "$OUT/reference-p${parallel}${suffix}.log"
    "$PYTHON" "$ROOT/benchmarks/cache_runtime_bench.py" \
      --base-url "http://127.0.0.1:${PORT}" \
      --model "$MODEL" \
      --revision "$REVISION" \
      --offline \
      --inference-mode reference_dense \
      --parallel "$parallel" \
      --client-concurrency "$clients" \
      --contexts "$CONTEXTS" \
      --workloads "$workload" \
      --prompt-style "$PROMPT_STYLE" \
      --prompt-text "$PROMPT_TEXT" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --runs "$RUNS" \
      --cache-type "$CACHE_TYPE" \
      --execution-dtype float16 \
      --write-reference \
      --write-parity "$parity" \
      --output "$reference"
    stop_server

    echo "== $INFERENCE_MODE parallel=$parallel clients=$clients workload=$workload =="
    run_server "$INFERENCE_MODE" "$parallel" "$OUT/target-p${parallel}${suffix}.log"
    "$PYTHON" "$ROOT/benchmarks/cache_runtime_bench.py" \
      --base-url "http://127.0.0.1:${PORT}" \
      --model "$MODEL" \
      --revision "$REVISION" \
      --offline \
      --inference-mode "$INFERENCE_MODE" \
      --parallel "$parallel" \
      --client-concurrency "$clients" \
      --contexts "$CONTEXTS" \
      --workloads "$workload" \
      --prompt-style "$PROMPT_STYLE" \
      --prompt-text "$PROMPT_TEXT" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --runs "$RUNS" \
      --cache-type "$CACHE_TYPE" \
      --execution-dtype float16 \
      --ttft-budget-ms "$TTFT_BUDGET_MS" \
      --decode-gap-budget-ms "$DECODE_GAP_BUDGET_MS" \
      --reference "$reference" \
      --parity-reference "$parity" \
      --parity-prefix-chars "$PARITY_PREFIX_CHARS" \
      --gate \
      --output "$target"
    stop_server
  done
}

run_workload "$WORKLOADS" ""
if [[ "$CANCELLATION" == "1" ]]; then
  run_workload cancellation "-cancellation"
fi

echo "wrote $OUT"
