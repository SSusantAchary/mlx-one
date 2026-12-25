"""Fresh-process accounting for existing dense KV codecs and materialization."""

from common import arguments, begin, benchmark, finish, metrics


def main():
    parser = arguments(__doc__)
    parser.add_argument("--bits", type=int, choices=[16, 8, 4], required=True)
    parser.add_argument("--tokens", type=int, choices=[128, 4096], required=True)
    args = parser.parse_args()
    mx, record = begin(args, f"kv-memory-{args.tokens}-{args.bits}")
    from mlx_one.core.cache import QuantizedKVCache

    mx.random.seed(7)
    k, v = [mx.random.normal((1, 2, args.tokens, 64)).astype(mx.float16) for _ in range(2)]
    mx.eval(k, v)
    mx.synchronize()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    bits = None if args.bits == 16 else args.bits
    cache = QuantizedKVCache(bits, bits)
    keys, values = cache.update(k, v)
    mx.eval(keys, values, cache._keys, cache._values)
    mx.synchronize()
    record.update(
        bits=args.bits,
        tokens=args.tokens,
        shape=[1, 2, args.tokens, 64],
        baseline_input_mlx_bytes=before,
        after_mlx_bytes=mx.get_active_memory(),
        peak_mlx_bytes=mx.get_peak_memory(),
        peak_extra_bytes=mx.get_peak_memory() - before,
        encoded_logical_bytes=cache.nbytes,
        encoded_allocated_bytes=cache.allocated_nbytes,
        returned_dense_bytes=keys.nbytes + values.nbytes,
        key_error=metrics(keys, k, mx),
        value_error=metrics(values, v, mx),
        scope="fresh process, one layer, input buffers retained; codec plus dense "
        "materialization, no model qualification",
        numeric_promoted=False,
    )
    nk, nv = [mx.ones((1, 2, 1, 64), dtype=mx.float16) for _ in range(2)]
    mx.eval(nk, nv)

    def append_from_same_state():
        clone = cache.clone()
        return clone.update(nk, nv)

    record["append_clone_materialize"] = benchmark(
        dict(append=append_from_same_state), trials=50, warmup=5, mx=mx
    )["append"]
    finish(args, record)


if __name__ == "__main__":
    main()
