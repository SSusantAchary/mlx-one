"""Stock-only cached/fresh diagnostic. No numerical policy or model math changes."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

from mlx_one.mlxboost.native.profiling import environment
from mlx_one.mlxboost.native.registry import digest_json, write_immutable


def metrics(a, b, mx):
    from mlx_one.inference_baseline import TOLERANCES

    dtype = str(a.dtype).rsplit(".", 1)[-1]
    atol, rtol = TOLERANCES[dtype]
    delta = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
    mx.eval(delta)
    return dict(
        dtype=dtype,
        shape=list(a.shape),
        max_abs_error=float(mx.max(delta).item()),
        mean_abs_error=float(mx.mean(delta).item()),
        exact=bool(mx.all(a == b).item()),
        atol=atol,
        rtol=rtol,
        within_tolerance=bool(mx.allclose(a, b, atol=atol, rtol=rtol).item()),
    )


@contextmanager
def trace_leaves(model, mx):
    import mlx.nn as nn
    from mlx.utils import tree_unflatten

    events, old, new = [], [], []

    def make(original, name):
        class Probe(type(original)):
            def __call__(self, *args, **kwargs):
                out = super().__call__(*args, **kwargs)
                events.append((name, args[0] if args else None, out))
                return out

            def as_linear(self, *args, **kwargs):
                out = super().as_linear(*args, **kwargs)
                events.append((name + ".as_linear", args[0], out))
                return out

        result = Probe.__new__(Probe)
        dict.__init__(result, original)
        result.__dict__.update(original.__dict__)
        return result

    for name, module in model.named_modules():
        if name and isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding, nn.RMSNorm)):
            old.append((name, module))
            new.append((name, make(module, name)))
    try:
        model.update_modules(tree_unflatten(new))
        yield events
    finally:
        model.update_modules(tree_unflatten(old))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-record", type=Path, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    import mlx.core as mx
    import mlx.nn as nn

    from mlx_one.text.loading import load_text_model

    checkpoint = json.loads(args.checkpoint_record.read_text())
    bundle = load_text_model(checkpoint["path"], revision=checkpoint["revision"], offline=True)
    model = bundle.model
    assert not any(type(m).__name__.startswith("G03") for _, m in model.named_modules())
    ids = bundle.tokenizer.encode("The history of local computing. " * 129)[:128]
    cache = model.make_cache()
    prefill = model(mx.array([ids]), cache=cache).logits
    mx.eval(prefill)
    token = int(mx.argmax(prefill[0, -1]).item())
    before = [c.offset for c in cache]
    with trace_leaves(model, mx) as cached_events:
        cached = model(mx.array([[token]]), cache=cache).logits[:, -1:, :]
        mx.eval(cached)
    fresh_cache = model.make_cache()
    with trace_leaves(model, mx) as fresh_events:
        fresh = model(mx.array([ids + [token]]), cache=fresh_cache).logits[:, -1:, :]
        mx.eval(fresh)
    original = dict(model.named_modules())
    rows, replay = [], []
    for (name, cx, cy), (other, fx, fy) in zip(cached_events, fresh_events, strict=True):
        assert name == other
        if not isinstance(cy, mx.array) or cy.ndim != 3:
            continue
        row = dict(module=name, output=metrics(cy[:, -1:, :], fy[:, -1:, :], mx))
        if isinstance(cx, mx.array) and cx.ndim == 3:
            row["input"] = metrics(cx[:, -1:, :], fx[:, -1:, :], mx)
        rows.append(row)
        layer = original.get(name)
        # Replay exactly the SAME activation through stock matrix vs vector
        # projection, independently of KV/RoPE/masks or the G03 implementation.
        if (
            len(replay) < 4
            and isinstance(layer, nn.QuantizedLinear)
            and isinstance(fx, mx.array)
            and fx.ndim == 3
        ):
            matrix = layer(fx)[:, -1:, :]
            vector = layer(fx[:, -1:, :])
            mx.eval(matrix, vector)
            # Small projection-only offline oracles distinguish storage rounding
            # from cache ownership. Never executed by inference or G03 kernels.
            w32 = mx.dequantize(
                layer.weight,
                layer.scales.astype(mx.float32),
                layer.biases.astype(mx.float32),
                bits=layer.bits,
                group_size=layer.group_size,
            )
            wt = mx.dequantize(
                layer.weight,
                layer.scales,
                layer.biases,
                bits=layer.bits,
                group_size=layer.group_size,
            )
            xv = fx[:, -1:, :].astype(mx.float32)
            oracle32 = (xv @ w32.T).astype(fx.dtype)
            oracle_t = (xv @ wt.astype(mx.float32).T).astype(fx.dtype)
            if "bias" in layer:
                oracle32, oracle_t = oracle32 + layer.bias, oracle_t + layer.bias
            mx.eval(oracle32, oracle_t)
            replay.append(
                dict(
                    module=name,
                    bits=layer.bits,
                    group_size=layer.group_size,
                    vector_vs_matrix=metrics(vector, matrix, mx),
                    cached_vs_same_input_vector=metrics(cy, vector, mx),
                    vector_vs_fp32_dequant_oracle=metrics(vector, oracle32, mx),
                    matrix_vs_fp32_dequant_oracle=metrics(matrix, oracle32, mx),
                    vector_vs_storage_dtype_dequant_oracle=metrics(vector, oracle_t, mx),
                    matrix_vs_storage_dtype_dequant_oracle=metrics(matrix, oracle_t, mx),
                )
            )
    plain = model(mx.array([ids + [token]]), cache=model.make_cache()).logits[:, -1:, :]
    mx.eval(plain)
    record = dict(
        schema_version=1,
        milestone="G03",
        scope="stock_reference_cache_diagnostic",
        model=checkpoint["repo"],
        revision=checkpoint["revision"],
        environment=environment(mx),
        g03_enabled=False,
        input_ids_sha256=digest_json(ids),
        prompt_tokens=len(ids),
        forced_token=token,
        cache_offsets_before=before,
        cache_offsets_after=[c.offset for c in cache],
        fresh_offsets=[c.offset for c in fresh_cache],
        cache_state_shapes=[[list(t.shape) for t in c.state()] for c in cache],
        full_mask="causal",
        incremental_mask=None,
        rope_fresh_offset=0,
        rope_cached_offset=len(ids),
        logits=metrics(cached, fresh, mx),
        traced_vs_plain_fresh=metrics(fresh, plain, mx),
        first_bitwise_divergence=next((r for r in rows if not r["output"]["exact"]), None),
        first_tolerance_divergence=next(
            (r for r in rows if not r["output"]["within_tolerance"]), None
        ),
        layer_trace=rows,
        stock_projection_replays=replay,
        approved_for_runtime=False,
    )
    print(write_immutable(args.output, record))


if __name__ == "__main__":
    main()
