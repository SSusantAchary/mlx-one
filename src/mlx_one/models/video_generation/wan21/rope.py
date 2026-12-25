"""3-axis rotary position embeddings for Wan 2.1."""

from __future__ import annotations

import mlx.core as mx


def get_rope_dimensions(head_dim: int) -> tuple[int, int, int]:
    """Return the frame, height and width dimension split for 3D RoPE."""
    d = head_dim
    frame_dim = d - 4 * (d // 6)
    height_dim = 2 * (d // 6)
    width_dim = 2 * (d // 6)
    return frame_dim, height_dim, width_dim


def _rope_3d(x, f, h, w, frame_dim, height_dim, width_dim, theta):
    batch = x.shape[0]
    seq = f * h * w
    heads = x.shape[2]

    x_frame = x[..., :frame_dim]
    x_height = x[..., frame_dim : frame_dim + height_dim]
    x_width = x[..., frame_dim + height_dim :]

    # Frame RoPE: [B, f*h*w, n, d] -> [B*h*w, n, f, d]
    x_frame = x_frame.reshape(batch, f, h * w, heads, frame_dim)
    x_frame = x_frame.transpose(0, 2, 3, 1, 4).reshape(batch * h * w, heads, f, frame_dim)
    x_frame = mx.fast.rope(
        x_frame, dims=frame_dim, traditional=True, base=theta, scale=1.0, offset=0
    )
    x_frame = x_frame.reshape(batch, h * w, heads, f, frame_dim)
    x_frame = x_frame.transpose(0, 3, 1, 2, 4).reshape(batch, seq, heads, frame_dim)

    # Height RoPE: [B, f*h*w, n, d] -> [B*f*w, n, h, d]
    x_height = x_height.reshape(batch, f, h, w, heads, height_dim)
    x_height = x_height.transpose(0, 1, 3, 4, 2, 5).reshape(
        batch * f * w, heads, h, height_dim
    )
    x_height = mx.fast.rope(
        x_height, dims=height_dim, traditional=True, base=theta, scale=1.0, offset=0
    )
    x_height = x_height.reshape(batch, f, w, heads, h, height_dim)
    x_height = x_height.transpose(0, 1, 4, 2, 3, 5).reshape(batch, seq, heads, height_dim)

    # Width RoPE: [B, f*h*w, n, d] -> [B*f*h, n, w, d]
    x_width = x_width.reshape(batch, f, h, w, heads, width_dim)
    x_width = x_width.transpose(0, 1, 2, 4, 3, 5).reshape(
        batch * f * h, heads, w, width_dim
    )
    x_width = mx.fast.rope(
        x_width, dims=width_dim, traditional=True, base=theta, scale=1.0, offset=0
    )
    x_width = x_width.reshape(batch, f, h, heads, w, width_dim)
    x_width = x_width.transpose(0, 1, 2, 4, 3, 5).reshape(batch, seq, heads, width_dim)

    return mx.concatenate([x_frame, x_height, x_width], axis=-1)


def rope_apply(
    x: mx.array,
    grid_sizes: list,
    head_dim: int,
    theta: float = 10000.0,
) -> mx.array:
    """Apply 3D RoPE to [B, L, H, D] using per-batch grid sizes."""
    f, h, w = grid_sizes[0]
    frame_dim, height_dim, width_dim = get_rope_dimensions(head_dim)
    return _rope_3d(x, f, h, w, frame_dim, height_dim, width_dim, theta)
