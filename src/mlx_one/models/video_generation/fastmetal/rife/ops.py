"""MLX ops used by the RIFE 4.25 decoder.

Ported from the pinned FastVideo vendored ``rife_mlx`` source
(``hao-ai-lab/FastVideo`` commit ``1b96b7ad978ad60377546a1fd3e1f069c14b0d58``,
``fastvideo/third_party/rife_mlx/ops``).
"""

from __future__ import annotations

import mlx.core as mx


def grid_sample_bilinear(
    inp: mx.array,
    grid: mx.array,
    align_corners: bool = True,
    padding_mode: str = "border",
) -> mx.array:
    """Bilinear grid_sample for NHWC input and normalized NHW2 grid."""
    if padding_mode != "border":
        raise NotImplementedError("only padding_mode='border' is needed for RIFE")
    n, h, w, c = inp.shape
    _, gh, gw, _ = grid.shape

    gx = grid[..., 0]
    gy = grid[..., 1]
    if align_corners:
        ix = (gx + 1) * 0.5 * (w - 1)
        iy = (gy + 1) * 0.5 * (h - 1)
    else:
        ix = ((gx + 1) * w - 1) * 0.5
        iy = ((gy + 1) * h - 1) * 0.5

    x0 = mx.floor(ix)
    y0 = mx.floor(iy)
    x1 = x0 + 1
    y1 = y0 + 1
    wx1 = ix - x0
    wx0 = 1.0 - wx1
    wy1 = iy - y0
    wy0 = 1.0 - wy1

    def clampx(a):
        return mx.clip(a, 0, w - 1).astype(mx.int32)

    def clampy(a):
        return mx.clip(a, 0, h - 1).astype(mx.int32)

    x0c, x1c = clampx(x0), clampx(x1)
    y0c, y1c = clampy(y0), clampy(y1)

    inp_flat = inp.reshape(n, h * w, c)

    def gather(yc, xc):
        idx = (yc * w + xc).reshape(n, gh * gw, 1)
        idx = mx.broadcast_to(idx, (n, gh * gw, c))
        gathered = mx.take_along_axis(inp_flat, idx, axis=1)
        return gathered.reshape(n, gh, gw, c)

    v00 = gather(y0c, x0c)
    v01 = gather(y0c, x1c)
    v10 = gather(y1c, x0c)
    v11 = gather(y1c, x1c)

    w00 = (wy0 * wx0)[..., None]
    w01 = (wy0 * wx1)[..., None]
    w10 = (wy1 * wx0)[..., None]
    w11 = (wy1 * wx1)[..., None]
    return v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11


def _sample_coords(out: int, in_: int, align_corners: bool) -> mx.array:
    dst = mx.arange(out, dtype=mx.float32)
    if align_corners:
        scale = (in_ - 1) / (out - 1) if out > 1 else 0.0
        return dst * scale
    scale = in_ / out
    return (dst + 0.5) * scale - 0.5


def _bilinear_1d(x: mx.array, axis: int, out: int, align_corners: bool) -> mx.array:
    in_ = x.shape[axis]
    if in_ == out:
        return x
    src = _sample_coords(out, in_, align_corners)
    i0 = mx.floor(src)
    i1 = i0 + 1
    w1 = src - i0
    w0 = 1.0 - w1
    i0 = mx.clip(i0, 0, in_ - 1).astype(mx.int32)
    i1 = mx.clip(i1, 0, in_ - 1).astype(mx.int32)
    g0 = mx.take(x, i0, axis=axis)
    g1 = mx.take(x, i1, axis=axis)
    shape = [1] * x.ndim
    shape[axis] = out
    w0 = w0.reshape(shape)
    w1 = w1.reshape(shape)
    return g0 * w0 + g1 * w1


def interpolate_bilinear(
    x: mx.array,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
    align_corners: bool = False,
) -> mx.array:
    """Bilinear resize for NHWC tensors."""
    _, h, w, _ = x.shape
    if size is not None:
        oh, ow = size
    else:
        oh, ow = int(round(h * scale_factor)), int(round(w * scale_factor))
    x = _bilinear_1d(x, axis=1, out=oh, align_corners=align_corners)
    x = _bilinear_1d(x, axis=2, out=ow, align_corners=align_corners)
    return x


def pixel_shuffle_nhwc(x: mx.array, r: int) -> mx.array:
    """NHWC pixel shuffle with torch-matching (C, r, r) channel ordering."""
    n, h, w, c_in = x.shape
    c = c_in // (r * r)
    x = x.reshape((n, h, w, c, r, r))
    x = mx.transpose(x, (0, 1, 4, 2, 5, 3))
    return x.reshape((n, h * r, w * r, c))
