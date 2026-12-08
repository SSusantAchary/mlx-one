"""Direct segmented Metal attention with bounded bindings and online softmax."""

from __future__ import annotations

import os
from functools import lru_cache


def page_bindings(rows):
    """Validate identities/layouts before exporting segment offsets to the GPU."""
    from mlx_one.engine.paged import KERNEL_VERSION

    pages, starts, indices = [], [], {}
    for row, cache in enumerate(rows):
        if sum(r.block.token_count for r in cache._blocks) != cache.offset:
            raise ValueError("paged table committed length mismatch")
        for index, ref in enumerate(cache._blocks):
            block = ref.block  # validates epoch/generation and owning reference
            layout = block.layout
            if (ref.pool is not cache.pool or layout is None or layout.version != 3
                    or layout.layer_id != cache.layer_id
                    or layout.page_tokens != cache.block_tokens
                    or layout.key_dtype != cache.dtype or layout.value_dtype != cache.dtype
                    or layout.kernel_version != KERNEL_VERSION
                    or layout.quantization_group_size != 32
                    or not layout.num_kv_heads or not layout.head_dim
                    or layout.quantization_bits not in {None, cache.bits}):
                raise ValueError("invalid paged arena ownership or layout")
            bits = layout.quantization_bits
            heads, dim, width = layout.num_kv_heads, layout.head_dim, layout.page_tokens
            padded = (dim + 31) // 32 * 32
            expected = ([(1, heads, width, dim)] * 2 if bits is None else
                        [(1, heads, width, padded // (2 if bits == 4 else 1)),
                         (1, heads, width, padded // 32), (1, heads, width, padded // 32)] * 2)
            dtypes = ([cache.dtype] * 2 if bits is None
                      else ["uint8", "float16", "float16"] * 2)
            if (not 0 < block.token_count <= width or len(block.state) != len(expected)
                    or bits is not None and (not block.immutable or block.token_count != width)
                    or any(tuple(t.shape) != shape or str(t.dtype).rsplit(".", 1)[-1] != dtype
                           for t, shape, dtype in zip(block.state, expected, dtypes, strict=True))):
                raise ValueError("paged arena tensor layout mismatch")
            # Repeated physical pages at different logical positions remain distinct bindings.
            key = (ref.block_id, index)
            if key not in indices:
                indices[key] = len(pages)
                pages.append(block)
                starts.append([-1] * len(rows))
            starts[indices[key]][row] = index * cache.block_tokens
    return pages, starts


def _read_expression(name, bits, dim):
    if bits is None:
        return f"float({name}[kh * P * D + t * D + d])"
    stride = (dim + 31) // 32 * 32
    index = f"(kh * P + t) * {stride} + d"
    encoded = (f"(({name}[({index}) / 2] >> ((d % 2) * 4)) & 15)"
               if bits == 4 else f"{name}[{index}]")
    group = f"(kh * P + t) * {stride // 32} + d / 32"
    return f"(float({encoded}) * float({name}s[{group}]) + float({name}b[{group}]))"


def kernel_source(formats, dim, row_count=1, *, parallel_pages=False):
    """Bounded segment tensors plus persistent per-row table chunks."""
    names = ["q", "segment_ids", "positions", "widths", "lengths", "scale"]
    names.extend(f"table{i}" for i in range(row_count))
    table = "table0"
    for i in range(1, row_count):
        table = f"(row == {i} ? table{i} : {table})"
    blocks = []
    for i, bits in enumerate(formats):
        for name in (f"k{i}", f"v{i}"):
            names.extend([name] if bits is None else [name, name + "s", name + "b"])
        k = _read_expression(f"k{i}", bits, dim).replace("kh * P", "(slot * HK + kh) * P")
        v = _read_expression(f"v{i}", bits, dim).replace("kh * P", "(slot * HK + kh) * P")
        if parallel_pages:
            blocks.append(f"""
        if (sid == segment_ids[{i}]) {{
            for (int t = 0; t < count; ++t) {{
                if (start + t >= lengths[row] || start + t > positions[row * Q + qi]) break;
                float score = 0.0f;
                for (uint j = 0; j < D / 32; ++j) {{
                    uint d = lane + j * 32;
                    score += query[j] * {k};
                }}
                score = simd_sum(score) * scale[0];
                float next_m = max(m, score);
                float alpha = exp(m - next_m), beta = exp(score - next_m);
                for (uint j = 0; j < D / 32; ++j) {{
                    uint d = lane + j * 32;
                    acc[j] = acc[j] * alpha + {v} * beta;
                }}
                l = l * alpha + beta;
                m = next_m;
            }}
        }}""")
            continue
        blocks.append(f"""
        for (uint page = 0; page < 16; ++page) {{
            int sid = table[page * 4], slot = table[page * 4 + 1];
            int start = table[page * 4 + 2], count = table[page * 4 + 3];
            if (sid != segment_ids[{i}] || qi >= widths[row]) continue;
            for (int t = 0; t < count; ++t) {{
                if (start + t >= lengths[row] || start + t > positions[row * Q + qi]) break;
                float kval = d < D ? {k} : 0.0f;
                dot[d] = d < D ? float(q[((row * H + head) * Q + qi) * D + d]) * kval : 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = W / 2; s > 0; s /= 2) {{
                    if (d < s) dot[d] += dot[d + s];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }}
                float score = dot[0] * scale[0];
                float next_m = max(m, score);
                float alpha = exp(m - next_m), beta = exp(score - next_m);
                float val = d < D ? {v} : 0.0f;
                acc = acc * alpha + val * beta;
                l = l * alpha + beta;
                m = next_m;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}""")
    if len(names) > 30:
        raise ValueError("Metal kernel exceeds its buffer binding limit")
    if parallel_pages:
        from mlx_one.metal_source import metal_source

        return names, metal_source("paged_attention_pages.metal", segments="\n".join(blocks))
    source = """
        uint d = thread_position_in_threadgroup.x;
        uint group = threadgroup_position_in_grid.y;
        uint qi = group % Q, head = (group / Q) % H, row = group / (Q * H);
        uint kh = head / (H / HK);
        threadgroup float dot[256];
        float m = -INFINITY, l = 0.0f, acc = 0.0f;
    """ + f"\n        auto table = {table};\n" + "\n".join(blocks) + """
        uint base = ((row * H + head) * Q + qi) * (D + 2);
        if (d < D) out[base + d] = acc;
        if (d == 0) { out[base + D] = m; out[base + D + 1] = l; }
    """
    return names, source


@lru_cache(maxsize=64)
def _kernel(formats, dim, rows=1, *, parallel_pages=False):
    import mlx.core as mx

    names, source = kernel_source(formats, dim, rows, parallel_pages=parallel_pages)
    tag = "".join(str(bits or 0) for bits in formats)
    variant = "pages" if parallel_pages else "serial"
    return mx.fast.metal_kernel(name=f"arena_attention_{variant}_{dim}_{rows}_{tag}",
                               input_names=names,
                               output_names=["out"], source=source,
                               ensure_row_contiguous=True)


@lru_cache(maxsize=1)
def _merge_pages_kernel():
    import mlx.core as mx

    from mlx_one.metal_source import metal_source

    return mx.fast.metal_kernel(
        name="arena_attention_merge_pages", input_names=["partial"], output_names=["out"],
        source=metal_source("paged_attention_merge.metal"),
    )


def _tree_sum(values):
    """Reproduce the serial kernel's ``dot[d] += dot[d + s]`` reduction order."""
    if len(values) == 1:
        return values[0]
    half = len(values) // 2
    merged = [f"({values[i]} + {values[i + half]})" for i in range(half)]
    return _tree_sum(merged)


def tiled_kernel_source(dim, row_count, segment_count):
    """Query-tiled prefill with one SIMD group per query.

    Each threadgroup stages one KV token at a time in threadgroup memory and
    shares it across the query SIMD groups. The online softmax and the value
    accumulator stay in FP32 registers.
    """
    names = ["q", "segment_ids", "positions", "widths", "lengths", "scale"]
    names.extend(f"table{i}" for i in range(row_count))
    table = "table0"
    for i in range(1, row_count):
        table = f"(row == {i} ? table{i} : {table})"
    blocks = []
    for i in range(segment_count):
        names.extend([f"k{i}", f"v{i}"])
        k = _read_expression(f"k{i}", None, dim).replace("kh * P", "(slot * HK + kh) * P")
        v = _read_expression(f"v{i}", None, dim).replace("kh * P", "(slot * HK + kh) * P")
        tree = _tree_sum([f"prod[{j}]" for j in range(dim // 32)])
        blocks.append(f"""
        for (uint page = 0; page < 16; ++page) {{
            int sid = table[page * 4], slot = table[page * 4 + 1];
            int start = table[page * 4 + 2], count = table[page * 4 + 3];
            if (sid != segment_ids[{i}]) continue;
            for (int t = 0; t < count; ++t) {{
                int key_pos = start + t;
                if (key_pos > max_pos || key_pos >= lengths[row]) break;
                for (uint d = tid; d < D; d += NT) {{
                    ksmem[d] = {k};
                    vsmem[d] = {v};
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active && key_pos <= query_pos) {{
                    float prod[D / 32];
                    for (uint j = 0; j < D / 32; ++j)
                        prod[j] = qv[j] * ksmem[lane + j * 32];
                    float dot = {tree};
                    dot += simd_shuffle_xor(dot, 16);
                    dot += simd_shuffle_xor(dot, 8);
                    dot += simd_shuffle_xor(dot, 4);
                    dot += simd_shuffle_xor(dot, 2);
                    dot += simd_shuffle_xor(dot, 1);
                    float score = dot * scale[0];
                    float new_m = max(m, score);
                    float alpha = exp(m - new_m), beta = exp(score - new_m);
                    for (uint j = 0; j < D / 32; ++j)
                        acc[j] = acc[j] * alpha + vsmem[lane + j * 32] * beta;
                    l = l * alpha + beta;
                    m = new_m;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}""")
    if len(names) > 30:
        raise ValueError("Metal kernel exceeds its buffer binding limit")
    source = f"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid % 32;
    uint q_local = tid / 32;
    uint q_tile = threadgroup_position_in_grid.x;
    uint group = threadgroup_position_in_grid.y;
    uint head = group % H;
    uint row = group / H;
    uint qi = q_tile * BQ + q_local;
    uint kh = head / (H / HK);
    uint NT = 32 * BQ;
    threadgroup float ksmem[D];
    threadgroup float vsmem[D];
    float qv[D / 32];
    float acc[D / 32];
    float m = -INFINITY, l = 0.0f;
    bool active = qi < uint(widths[row]);
    int query_pos = active ? positions[row * Q + qi] : -1;
    for (uint j = 0; j < D / 32; ++j) {{
        qv[j] = active ? float(q[((row * H + head) * Q + qi) * D + lane + j * 32]) : 0.0f;
        acc[j] = 0.0f;
    }}
    int max_pos = -1;
    uint end = min((q_tile + 1) * BQ, uint(widths[row]));
    for (uint i = q_tile * BQ; i < end; ++i)
        max_pos = max(max_pos, positions[row * Q + i]);
    auto table = {table};
""" + "\n".join(blocks) + """
    if (qi < Q) {
        uint base = ((row * H + head) * Q + qi) * (D + 2);
        if (active) {
            for (uint j = 0; j < D / 32; ++j)
                out[base + lane + j * 32] = acc[j];
            if (lane == 0) { out[base + D] = m; out[base + D + 1] = l; }
        } else {
            for (uint j = 0; j < D / 32; ++j)
                out[base + lane + j * 32] = 0.0f;
            if (lane == 0) { out[base + D] = -INFINITY; out[base + D + 1] = 0.0f; }
        }
    }
"""
    return names, source


@lru_cache(maxsize=64)
def _tiled_kernel(dim, rows, segments):
    import mlx.core as mx

    names, source = tiled_kernel_source(dim, rows, segments)
    return mx.fast.metal_kernel(
        name=f"arena_attention_tiled_{dim}_{rows}_{segments}",
        input_names=names, output_names=["out"], source=source,
        ensure_row_contiguous=True)


def _tiled_prefill_enabled():
    return os.environ.get("MLX_ONE_PAGED_TILED_PREFILL") == "1"


def paged_attention(queries, rows, positions, widths, *, scale):
    import mlx.core as mx

    from mlx_one.engine.modes import ModelCapabilityUnsupported

    batch, heads, length, dim = queries.shape
    if (len(rows) != batch or len(positions) != batch or len(widths) != batch
            or any(len(p) != length for p in positions)
            or any(w < 1 or w > length for w in widths)
            or any(not c._blocks or c.offset < w for c, w in zip(rows, widths, strict=True))):
        raise ValueError("invalid paged query row mapping")
    if batch > 8:
        raise ModelCapabilityUnsupported("paged attention supports at most eight rows")
    if dim < 1 or dim > 256 or heads % rows[0]._blocks[0].block.layout.num_kv_heads:
        raise ModelCapabilityUnsupported("paged attention supports GQA head dimensions 1..256")
    if not hasattr(mx, "fast") or not hasattr(mx.fast, "metal_kernel"):
        raise ModelCapabilityUnsupported("paged attention requires MLX Metal custom kernels")
    arena = rows[0].pool
    for cache in rows:
        if cache.pool is not arena:
            raise ValueError("batch spans page arenas")
        cache.page_table.validate(cache._blocks)
        from mlx_one.engine.paged import KERNEL_VERSION

        if sum(r.block.token_count for r in cache._blocks) != cache.offset:
            raise ValueError("page table committed length mismatch")
        for reference in cache._blocks:
            layout = reference.block.layout
            if (layout.version != 3 or layout.kernel_version != KERNEL_VERSION
                    or layout.layer_id != cache.layer_id or layout.page_tokens != cache.block_tokens
                    or layout.key_dtype != cache.dtype or layout.value_dtype != cache.dtype
                    or layout.quantization_bits not in {None, cache.bits}):
                raise ModelCapabilityUnsupported("unsupported arena page layout")
    parallel_pages = batch == length == 1 and dim in (64, 128) and rows[0].bits is None
    tiled_prefill = (_tiled_prefill_enabled() and length > 1 and dim in (64, 128, 256)
                     and queries.dtype == mx.float16
                     and all(row.dtype == "float16" and row.bits is None for row in rows))
    accum = maximum = normalizer = None
    pos, real_widths = mx.array(positions), mx.array(widths)
    lengths = mx.array([c.offset for c in rows])
    empty = mx.array([[-1, -1, 0, 0]] * 16, dtype=mx.int32)
    chunk_segments = {}
    for cache in rows:
        for index, entry in cache.page_table.entries.items():
            chunk_segments.setdefault(index // 16, set()).add(entry[0])
    with arena.lease():
        chunks = sorted(chunk_segments.items())
        partitions = [
            ([c.page_table.chunks.get(chunk, empty) for c in rows], ids, 16)
            for chunk, ids in chunks
        ]
        if parallel_pages and 1 < len(chunks) <= 8:
            all_ids = set().union(*(ids for _, ids in chunks))
            if len(all_ids) <= (30 - 6 - batch) // 2:
                table = mx.concatenate([tables[0] for tables, _, _ in partitions], axis=0)
                partitions = [([table], all_ids, table.shape[0])]
        for tables, ids, pages in partitions:
            ids = sorted(ids)
            # 6 common + B tables + at most 24 segment arrays fit Metal's 31 bindings.
            quantized = any(arena.segments[sid].layout.quantization_bits for sid in ids)
            group_size = max(1, (30 - 6 - batch) // (6 if quantized else 2))
            for start in range(0, len(ids), group_size):
                selected = ids[start:start + group_size]
                segments = [arena.segments[sid] for sid in selected]
                formats = tuple(s.layout.quantization_bits for s in segments)
                inputs = [queries, mx.array(selected), pos, real_widths, lengths,
                          mx.array([scale], dtype=mx.float32)]
                inputs.extend(tables)
                for segment in segments:
                    inputs.extend(segment.state)
                warp = 32 if parallel_pages else 1 << max(5, (dim - 1).bit_length())
                layout = segments[0].layout
                if any((s.layout.head_dim, s.layout.num_kv_heads, s.layout.page_tokens)
                       != (dim, layout.num_kv_heads, rows[0].block_tokens) for s in segments):
                    raise ModelCapabilityUnsupported("incompatible arena segment layouts")
                output_shape = (batch, heads, length, dim + 2)
                if tiled_prefill:
                    bq = 4
                    partial = _tiled_kernel(dim, batch, len(formats))(
                        inputs=inputs,
                        template=[("H", heads), ("HK", layout.num_kv_heads), ("Q", length),
                                  ("D", dim), ("P", rows[0].block_tokens),
                                  ("BQ", bq)],
                        grid=(32 * bq * ((length + bq - 1) // bq), batch * heads, 1),
                        threadgroup=(32 * bq, 1, 1),
                        output_shapes=[output_shape], output_dtypes=[mx.float32])[0]
                else:
                    template = [("B", batch), ("H", heads), ("HK", layout.num_kv_heads),
                                ("Q", length), ("D", dim), ("P", rows[0].block_tokens),
                                ("W", warp)]
                    kernel = (_kernel(formats, dim, batch, parallel_pages=True)
                              if parallel_pages else _kernel(formats, dim, batch))
                    partial = kernel(
                        inputs=inputs, template=template,
                        grid=(warp, batch * heads * length, pages if parallel_pages else 1),
                        threadgroup=(warp, 1, 1),
                        output_shapes=[(pages, *output_shape) if parallel_pages else output_shape],
                        output_dtypes=[mx.float32])[0]
                if parallel_pages and len(partitions) == 1 and len(ids) <= group_size:
                    result = _merge_pages_kernel()(
                        inputs=[partial[:, 0, :, 0]],
                        template=[("T", queries.dtype), ("D", dim)],
                        grid=(32, heads, 1), threadgroup=(32, 1, 1),
                        output_shapes=[queries.shape], output_dtypes=[queries.dtype],
                    )[0]
                    mx.eval(result)
                    return result
                pm = partial[..., dim:dim + 1]
                pl, pa = partial[..., dim + 1:], partial[..., :dim]
                if parallel_pages:
                    merged_max = mx.max(pm, axis=0)
                    center = mx.where(merged_max == -float("inf"), 0, merged_max)
                    factor = mx.exp(pm - center)
                    pm = merged_max
                    pl = mx.sum(pl * factor, axis=0)
                    pa = mx.sum(pa * factor, axis=0)
                if accum is None:
                    maximum, normalizer, accum = pm, pl, pa
                else:
                    new_max = mx.maximum(maximum, pm)
                    center = mx.where(normalizer + pl > 0, new_max, 0)
                    a = mx.exp(mx.where(normalizer > 0, maximum, -float("inf")) - center)
                    b = mx.exp(mx.where(pl > 0, pm, -float("inf")) - center)
                    accum, normalizer = accum * a + pa * b, normalizer * a + pl * b
                    maximum = new_max
                # Bound partial-result lifetime instead of retaining all partitions.
                mx.eval(accum, normalizer, maximum)
        result = (accum / mx.maximum(normalizer, 1e-20)).astype(queries.dtype)
        mx.eval(result)
        return result


def numpy_paged_attention(queries, rows, positions, widths, *, scale):
    """Independent CPU oracle. Never selected by a production runner."""
    import numpy as np

    pages, starts = page_bindings(rows)
    result = np.zeros_like(queries)
    for row in range(queries.shape[0]):
        for head in range(queries.shape[1]):
            for query in range(widths[row]):
                maximum, normalizer, accum = -np.inf, 0.0, np.zeros(queries.shape[-1])
                for page, offsets in zip(pages, starts, strict=True):
                    if offsets[row] < 0:
                        continue
                    dim = page.layout.head_dim
                    kh = head // (queries.shape[1] // page.layout.num_kv_heads)
                    for token in range(page.token_count):
                        if offsets[row] + token > positions[row][query]:
                            continue
                        vectors = []
                        for at in ((0, 3) if page.layout.quantization_bits else (0, 1)):
                            data = page.state[at][0, kh, token]
                            if page.layout.quantization_bits:
                                bits = page.layout.quantization_bits
                                if bits == 4:
                                    data = np.stack((data & 15, data >> 4), axis=-1).reshape(-1)
                                data = (data.astype(np.float32).reshape(-1, 32)
                                        * page.state[at + 1][0, kh, token, :, None]
                                        + page.state[at + 2][0, kh, token, :, None])
                                data = data.reshape(-1)[:dim]
                            vectors.append(data.astype(np.float32))
                        score = float(np.dot(queries[row, head, query].astype(np.float32),
                                             vectors[0])) * scale
                        new_max = max(maximum, score)
                        a, b = np.exp(maximum - new_max), np.exp(score - new_max)
                        accum, normalizer = accum * a + vectors[1] * b, normalizer * a + b
                        maximum = new_max
                result[row, head, query] = accum / max(normalizer, 1e-20)
    return result
