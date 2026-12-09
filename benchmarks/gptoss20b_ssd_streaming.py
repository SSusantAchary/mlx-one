"""Qualify SSD-backed expert streaming at 2K against the resident reference.

The resident reference runs first with stock expert execution.  The same loaded
model then replaces every layer's experts with the byte-bounded streaming cache
and reruns the identical prompt at 100/75/50/25% expert-byte budgets.  Token
IDs, final logits, selected-layer hidden states, and all-layer KV are compared.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np
from gptoss20b_common import ROOT, environment, prompt_ids, save, swap_usage


def _state(cache):
    pairs = []
    for entry in cache:
        keys, values = entry.state()
        if keys is not None:
            pairs.append((keys, values))
    return pairs


def run_once(model, ids, output_tokens, chunk, eos_ids, *, capture, expert_cache=None):
    import mlx.core as mx

    kv_cache = model.make_cache()
    mx.reset_peak_memory()
    swap_before = swap_usage()
    started = time.perf_counter()
    hidden = None
    if expert_cache is not None:
        expert_cache.reset_stats()
    for start in range(0, len(ids), chunk):
        part = ids[start:start + chunk]
        out = model(
            mx.array([part]),
            cache=kv_cache,
            logits_mode="last_only" if start + chunk >= len(ids) else "no_logits",
            output_hidden_states=capture,
        )
        mx.eval(out.last_hidden_state)
        if capture:
            hidden = out.hidden_states
    logits = out.logits[0, -1, :]
    selected = int(mx.argmax(logits))
    mx.eval(selected)
    prefill_done = time.perf_counter()
    prefill_stats = expert_cache.stats() if expert_cache is not None else None
    ttft = prefill_done - started
    generated = [selected]
    if expert_cache is not None:
        expert_cache.reset_stats()
    decode_started = time.perf_counter()
    for _ in range(output_tokens - 1):
        out = model(mx.array([[generated[-1]]]), cache=kv_cache, logits_mode="last_only")
        mx.eval(out.logits)
        token = int(mx.argmax(out.logits[0, -1, :]))
        generated.append(token)
        if token in eos_ids:
            break
    decode_done = time.perf_counter()
    decode_stats = expert_cache.stats() if expert_cache is not None else None
    decode_count = len(generated) - 1
    kv = _state(kv_cache)
    if capture:
        mx.eval([t for pair in kv for t in pair])
        selected_hidden = [hidden[i] for i in (1, 13, 23, 24)]
        mx.eval(selected_hidden)
    else:
        selected_hidden = None
    swap_after = swap_usage()
    return {
        "ttft_seconds": ttft,
        "prefill_seconds": prefill_done - started,
        "decode_seconds": decode_done - decode_started,
        "decode_tps": decode_count / (decode_done - decode_started) if decode_count else None,
        "generated_tokens": len(generated),
        "finish_reason": "eos" if generated[-1] in eos_ids else "length",
        "token_ids": generated,
        "token_sha256": __import__("hashlib").sha256(
            json.dumps(generated).encode("ascii")
        ).hexdigest(),
        "logits": np.array(logits.astype(mx.float32)) if capture else None,
        "hidden": [np.array(h.astype(mx.float32)) for h in selected_hidden]
        if capture else None,
        "kv": [(np.array(k.astype(mx.float32)), np.array(v.astype(mx.float32)))
               for k, v in kv] if capture else None,
        "peak_active_bytes": mx.get_peak_memory(),
        "active_bytes": mx.get_active_memory(),
        "cache_bytes": mx.get_cache_memory(),
        "swap_delta_bytes": (
            swap_after["used_bytes"] - swap_before["used_bytes"]
            if swap_after["used_bytes"] is not None and swap_before["used_bytes"] is not None
            else None
        ),
        "prefill_cache_stats": prefill_stats,
        "decode_cache_stats": decode_stats,
    }


def compare(reference, candidate):
    result = {
        "token_ids_equal": reference["token_ids"] == candidate["token_ids"],
        "generated_tokens_equal": reference["generated_tokens"] == candidate["generated_tokens"],
    }
    if reference["logits"] is not None and candidate["logits"] is not None:
        result["logits_max_abs"] = float(
            np.max(np.abs(reference["logits"] - candidate["logits"]))
        )
        result["hidden_max_abs"] = [
            float(np.max(np.abs(a - b)))
            for a, b in zip(reference["hidden"], candidate["hidden"], strict=True)
        ]
        result["kv_max_abs"] = [
            float(max(np.max(np.abs(ak - bk)), np.max(np.abs(av - bv))))
            for (ak, av), (bk, bv) in zip(reference["kv"], candidate["kv"], strict=True)
        ]
        result["kv_layers"] = len(reference["kv"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--prompt-length", type=int, default=2048)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--prefill-chunk", type=int, default=512)
    parser.add_argument("--budgets", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path; existing measurement evidence is preserved")

    import mlx.core as mx

    from mlx_one.mlxboost.expert_cache import ExpertCache, enable_expert_streaming
    from mlx_one.mlxboost.expert_index import ExpertIndex
    from mlx_one.text.loading import load_text_model

    identity = json.loads(args.identity.read_text())
    result = {
        "status": "RUNNING",
        "checkpoint": identity,
        "environment": environment(mx),
        "protocol": {
            "backend": "native MLX-One",
            "batch": 1,
            "sampling": "greedy",
            "speculation": False,
            "prefix_reuse": False,
            "prompt_tokens": args.prompt_length,
            "output_budget": args.output_tokens,
            "prefill_chunk": args.prefill_chunk,
            "budgets": args.budgets,
        },
        "runs": [],
    }
    save(args.output, result)
    with (ROOT / "local/gptoss20b/hardware.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bundle = load_text_model(
            identity["repo_id"],
            revision=identity["revision"],
            checkpoint_path=args.model,
            offline=True,
            expected_files={k: v["sha256"] for k, v in identity["files"].items()},
        )
        model = bundle.model
        ids = prompt_ids(bundle.tokenizer, args.prompt_length)
        eos = bundle.eos_token_ids
        index = ExpertIndex(
            args.model,
            revision=identity["revision"],
            expected_files=identity["files"],
            num_layers=model.config.num_hidden_layers,
            num_experts=model.config.num_local_experts,
        )
        total_expert_bytes = index.total_expert_nbytes()
        result["expert_index"] = {
            "num_layers": index.num_layers,
            "num_experts": index.num_experts,
            "expert_bytes": index.expert_nbytes(0, 0),
            "total_expert_bytes": total_expert_bytes,
        }
        resident = run_once(model, ids, args.output_tokens, args.prefill_chunk, eos,
                            capture=True)
        resident["mode"] = "resident"
        resident["active_after_load"] = mx.get_active_memory()
        result["runs"].append({k: v for k, v in resident.items()
                               if k not in ("logits", "hidden", "kv")})
        result["resident_reference"] = {
            "token_sha256": resident["token_sha256"],
            "generated_tokens": resident["generated_tokens"],
            "ttft_seconds": resident["ttft_seconds"],
            "decode_tps": resident["decode_tps"],
            "peak_active_bytes": resident["peak_active_bytes"],
        }
        save(args.output, result)
        cache = None
        for budget in args.budgets:
            budget_bytes = int(total_expert_bytes * budget)
            if cache is None:
                cache = enable_expert_streaming(model, index, budget_bytes=budget_bytes)
            else:
                new_cache = ExpertCache(
                    index,
                    budget_bytes=budget_bytes,
                    num_layers=model.config.num_hidden_layers,
                    num_experts=model.config.num_local_experts,
                )
                for layer in model.model.layers:
                    layer.mlp.experts.cache = new_cache
                cache = new_cache
            mx.clear_cache()
            cache.ensure_ready()
            run = run_once(model, ids, args.output_tokens, args.prefill_chunk, eos,
                           capture=True, expert_cache=cache)
            run["mode"] = "streaming"
            run["budget_fraction"] = budget
            run["cache_stats"] = cache.stats()
            run["comparison"] = compare(resident, run)
            result["runs"].append({k: v for k, v in run.items()
                                   if k not in ("logits", "hidden", "kv")})
            save(args.output, result)
            print(json.dumps({
                "budget": budget,
                "ttft_seconds": run["ttft_seconds"],
                "decode_tps": run["decode_tps"],
                "peak_active_bytes": run["peak_active_bytes"],
                "cache": run["cache_stats"],
                "comparison": run["comparison"],
            }), flush=True)
        index.close()
        result["status"] = "MEASURED"
        save(args.output, result)


if __name__ == "__main__":
    main()
