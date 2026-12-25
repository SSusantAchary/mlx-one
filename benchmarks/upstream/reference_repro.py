"""Stock-only first-divergence trace and minimal packed matrix/vector reproducer."""

import json
import sys
from collections import Counter
from contextlib import contextmanager

from common import arguments, begin, finish, metrics, sha


@contextmanager
def trace(model, mx):
    """Observe returned Python frame locals; never replace a module or operation.

    No tensor is forced from the callback. Numeric inspection happens after
    the ordinary final logits have been evaluated and synchronized.
    """
    names = {id(layer): name for name, layer in model.named_modules()}
    events, ordinals = [], Counter()
    previous = sys.getprofile()

    def callback(frame, event, result):
        function = frame.f_code.co_name
        local = frame.f_locals
        name = names.get(id(local.get("self")))
        if name is not None and function in {"__call__", "as_linear"}:
            if function == "as_linear":
                name += ".as_linear"
            if event == "call":
                value = local.get("x")
                if isinstance(value, mx.array) and value.ndim >= 3:
                    events.append((name + ".input", value, 2 if value.ndim == 4 else 1))
                return
            if event != "return":
                return
            for key in ("queries", "keys", "values", "output", "r", "h", "out", "hidden"):
                value = local.get(key)
                if isinstance(value, mx.array) and value.ndim >= 3:
                    events.append((name + "." + key, value, 2 if value.ndim == 4 else 1))
            if isinstance(result, mx.array) and result.ndim >= 3:
                events.append((name + ".return", result, 2 if result.ndim == 4 else 1))
        elif (
            event == "return"
            and function in {"rotary", "scaled_dot_product_attention"}
            and isinstance(result, mx.array)
        ):
            parent = frame.f_back
            parent_name = names.get(id(parent.f_locals.get("self"))) if parent else None
            if parent_name is not None:
                ordinal = ordinals[(parent_name, function)]
                ordinals[(parent_name, function)] += 1
                events.append((parent_name + f".{function}.{ordinal}", result, 2))

    sys.setprofile(callback)
    try:
        yield events
    finally:
        sys.setprofile(previous)


def last(value, axis):
    index = [slice(None)] * value.ndim
    index[axis] = slice(-1, None)
    return value[tuple(index)]


def run_path(model, ids, token, mx, *, chunk=None, observed=False):
    cache = model.make_cache()
    if chunk:
        for start in range(0, len(ids), chunk):
            mx.eval(model(mx.array([ids[start : start + chunk]]), cache=cache).logits)
        mx.synchronize()
        input_ids = [token]
    else:
        input_ids = ids + [token]
    events = []
    if observed:
        with trace(model, mx) as events:
            out = model(mx.array([input_ids]), cache=cache)
            mx.eval(out.logits)
            mx.synchronize()
    else:
        out = model(mx.array([input_ids]), cache=cache)
        mx.eval(out.logits)
        mx.synchronize()
    return out, cache, events


def main():
    parser = arguments(__doc__)
    args = parser.parse_args()
    mx, record = begin(args, "reference-repro-final")
    # Resolve from repository, rather than guessing the run depth.
    from pathlib import Path

    import numpy as np

    from mlx_one.text.loading import load_text_model

    checkpoint = json.loads(Path("local/mlxboost-g03/qwen25-q8-path.json").read_text())
    bundle = load_text_model(checkpoint["path"], revision=checkpoint["revision"], offline=True)
    model = bundle.model
    ids = bundle.tokenizer.encode("The history of local computing. " * 129)[:128]
    initial = model(mx.array([ids]), cache=model.make_cache()).logits
    mx.eval(initial)
    token = int(mx.argmax(initial[0, -1]).item())
    cached, cache, ce = run_path(model, ids, token, mx, chunk=128, observed=True)
    fresh, fresh_cache, fe = run_path(model, ids, token, mx, observed=True)
    repeat, repeat_cache, _ = run_path(model, ids, token, mx, chunk=128)
    plain, _, _ = run_path(model, ids, token, mx)
    record.update(
        checkpoint=checkpoint,
        forced_token=token,
        input_ids=ids,
        reference_mode="original unchanged FP16 checkpoint, stock operations only",
        repeatability=metrics(cached.logits, repeat.logits, mx),
        trace_vs_plain_fresh=metrics(fresh.logits, plain.logits, mx),
        cached_vs_fresh=metrics(cached.logits[:, -1:, :], fresh.logits[:, -1:, :], mx),
        final_hidden=metrics(cached.last_hidden_state[:, -1:], fresh.last_hidden_state[:, -1:], mx),
        cached_argmax=int(mx.argmax(cached.logits[0, -1]).item()),
        fresh_argmax=int(mx.argmax(fresh.logits[0, -1]).item()),
        cache_offsets=[c.offset for c in cache],
        fresh_offsets=[c.offset for c in fresh_cache],
        masks=dict(fresh="causal", cached=None),
        position_ids="None: original offset-based RoPE",
        before_evaluation="callback records only shape/dtype/array references; values not read",
        forcing="ordinary final logits eval/synchronize precedes trace-tensor inspection",
        trace=[],
        cache_state=[],
        tensor_controls=[],
    )
    assert [x[0] for x in ce] == [x[0] for x in fe]
    for (name, left, axis), (_, right, _) in zip(ce, fe, strict=True):
        row = dict(stage=name, **metrics(last(left, axis), last(right, axis), mx))
        record["trace"].append(row)
    for layer, (a, b, again) in enumerate(zip(cache, fresh_cache, repeat_cache, strict=True)):
        for component, (left, right, repeated) in enumerate(
            zip(a.state(), b.state(), again.state(), strict=True)
        ):
            record["cache_state"].append(
                dict(
                    layer=layer,
                    component=component,
                    repeat=metrics(left, repeated, mx),
                    full=metrics(left, right, mx),
                    old_prefix=metrics(left[:, :, :128], right[:, :, :128], mx),
                    new_position=metrics(left[:, :, -1:], right[:, :, -1:], mx),
                )
            )
    for chunk in (64, 1):
        out, _, _ = run_path(model, ids, token, mx, chunk=chunk)
        record[f"chunk_{chunk}_vs_cached"] = metrics(out.logits, cached.logits, mx)
    record["first_bitwise_divergence"] = next(r for r in record["trace"] if not r["exact"])
    record["first_policy_divergence"] = next(r for r in record["trace"] if not r["correct"])

    layer = model.model.layers[0].self_attn.q_proj
    normalized = next(
        value for name, value, _ in fe if name == "model.layers.0.self_attn.q_proj.input"
    )
    original_x = normalized[:, -1, :]
    raw = dict(
        packed_weight=np.asarray(layer.weight),
        scales=np.asarray(layer.scales),
        biases=np.asarray(layer.biases),
        x=np.asarray(original_x),
    )
    for dtype in (mx.float16, mx.bfloat16):
        x = original_x.astype(dtype)
        scales, biases = layer.scales.astype(dtype), layer.biases.astype(dtype)
        expected = mx.quantized_matmul(
            x,
            layer.weight,
            scales=scales,
            biases=biases,
            bits=layer.bits,
            group_size=layer.group_size,
            transpose=True,
        )
        dense32 = mx.dequantize(
            layer.weight,
            scales.astype(mx.float32),
            biases.astype(mx.float32),
            bits=layer.bits,
            group_size=layer.group_size,
        )
        dense_storage = mx.dequantize(
            layer.weight, scales, biases, bits=layer.bits, group_size=layer.group_size
        )
        oracle32 = (x.astype(mx.float32) @ dense32.T).astype(dtype)
        oracle_storage = (x.astype(mx.float32) @ dense_storage.astype(mx.float32).T).astype(dtype)
        if "bias" in layer:
            expected, oracle32, oracle_storage = (
                v + layer.bias.astype(dtype) for v in (expected, oracle32, oracle_storage)
            )
        for rows in (1, 2, 4, 6, 8, 12, 13, 16, 128):
            matrix_x = mx.contiguous(mx.broadcast_to(x, (rows, x.shape[-1])))
            actual = mx.quantized_matmul(
                matrix_x,
                layer.weight,
                scales=scales,
                biases=biases,
                bits=layer.bits,
                group_size=layer.group_size,
                transpose=True,
            )[-1:]
            if "bias" in layer:
                actual = actual + layer.bias.astype(dtype)
            mx.eval(actual, expected, oracle32, oracle_storage)
            mx.synchronize()
            record["tensor_controls"].append(
                dict(
                    M=rows,
                    dtype=str(dtype),
                    metadata_scope="original FP16 values"
                    if dtype == mx.float16
                    else "explicit offline BF16 metadata/activation cast, same packed bytes; "
                    "not original model qualification",
                    vector=metrics(actual, expected, mx),
                    fp32_oracle=metrics(actual, oracle32, mx),
                    storage_oracle=metrics(actual, oracle_storage, mx),
                )
            )
            if dtype == mx.float16 and rows in (1, 2, 13, 128):
                raw[f"output_M{rows}"] = np.asarray(actual)
        if dtype == mx.float16:
            raw.update(fp32_oracle=np.asarray(oracle32), storage_oracle=np.asarray(oracle_storage))
    directory = args.run / "diagnostics"
    directory.mkdir(exist_ok=True)
    path = directory / "stock-q8-matrix-vector-inputs-final.npz"
    with path.open("xb") as file:
        np.savez(file, **raw)
    record["raw_tensors"] = dict(path=str(path.relative_to(args.run)), sha256=sha(path))
    record["resolution"] = "OPEN; no reference-semantic change or production patch"
    finish(args, record)


if __name__ == "__main__":
    main()
