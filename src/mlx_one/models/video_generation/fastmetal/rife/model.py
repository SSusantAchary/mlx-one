"""MLX port of the RIFE 4.25 IFNet decoder.

Ported from the pinned FastVideo vendored ``rife_mlx`` source
(``hao-ai-lab/FastVideo`` commit ``1b96b7ad978ad60377546a1fd3e1f069c14b0d58``,
``fastvideo/third_party/rife_mlx/model``).
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .ops import grid_sample_bilinear, interpolate_bilinear, pixel_shuffle_nhwc

_SLOPE = 0.2
_grid_cache: dict[tuple[int, int, int], mx.array] = {}


def _lrelu(x):
    return nn.leaky_relu(x, _SLOPE)


def _identity_grid(n: int, h: int, w: int) -> mx.array:
    key = (n, h, w)
    if key not in _grid_cache:
        xs = mx.linspace(-1.0, 1.0, w).reshape(1, 1, w, 1)
        xs = mx.broadcast_to(xs, (n, h, w, 1))
        ys = mx.linspace(-1.0, 1.0, h).reshape(1, h, 1, 1)
        ys = mx.broadcast_to(ys, (n, h, w, 1))
        _grid_cache[key] = mx.concatenate([xs, ys], axis=-1)
    return _grid_cache[key]


def warp(ten_input: mx.array, ten_flow: mx.array) -> mx.array:
    """Backward warp an NHWC tensor with pixel-space (x, y) flow."""
    n, h, w, _ = ten_flow.shape
    grid = _identity_grid(n, h, w)
    fx = ten_flow[..., 0:1] / ((w - 1.0) / 2.0)
    fy = ten_flow[..., 1:2] / ((h - 1.0) / 2.0)
    g = grid + mx.concatenate([fx, fy], axis=-1)
    return grid_sample_bilinear(ten_input, g, align_corners=True, padding_mode="border")


class Conv(nn.Module):
    """Conv2d + LeakyReLU(0.2)."""

    def __init__(self, i, o, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(i, o, kernel_size=k, stride=s, padding=p)

    def __call__(self, x):
        return _lrelu(self.conv(x))


class ResConv(nn.Module):
    """Residual conv with a per-channel beta gate."""

    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1)
        self.beta = mx.ones((1, 1, 1, c))

    def __call__(self, x):
        return _lrelu(self.conv(x) * self.beta + x)


class Head(nn.Module):
    """Feature encoder."""

    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.cnn1 = nn.Conv2d(16, 16, 3, stride=1, padding=1)
        self.cnn2 = nn.Conv2d(16, 16, 3, stride=1, padding=1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, stride=2, padding=1)

    def __call__(self, x):
        x = _lrelu(self.cnn0(x))
        x = _lrelu(self.cnn1(x))
        x = _lrelu(self.cnn2(x))
        return self.cnn3(x)


class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = [Conv(in_planes, c // 2, 3, 2, 1), Conv(c // 2, c, 3, 2, 1)]
        self.convblock = [ResConv(c) for _ in range(8)]
        self.lastconv = nn.ConvTranspose2d(c, 4 * 13, 4, stride=2, padding=1)

    def __call__(self, x, flow=None, scale=1):
        x = interpolate_bilinear(x, scale_factor=1.0 / scale, align_corners=False)
        if flow is not None:
            flow = interpolate_bilinear(
                flow, scale_factor=1.0 / scale, align_corners=False
            ) * (1.0 / scale)
            x = mx.concatenate([x, flow], axis=-1)
        feat = self.conv0[0](x)
        feat = self.conv0[1](feat)
        for blk in self.convblock:
            feat = blk(feat)
        tmp = pixel_shuffle_nhwc(self.lastconv(feat), 2)
        tmp = interpolate_bilinear(tmp, scale_factor=scale, align_corners=False)
        flow = tmp[..., :4] * scale
        mask = tmp[..., 4:5]
        feat = tmp[..., 5:]
        return flow, mask, feat


class IFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()

    def __call__(self, x, timestep=0.5, scale_list=(16, 8, 4, 2, 1)):
        channel = x.shape[-1] // 2
        img0 = x[..., :channel]
        img1 = x[..., channel:]
        n, h, w, _ = img0.shape
        timestep = mx.full((n, h, w, 1), float(timestep))

        f0 = self.encode(img0[..., :3])
        f1 = self.encode(img1[..., :3])
        flow_list, merged, mask_list = [], [], []
        warped_img0, warped_img1 = img0, img1
        flow = None
        mask = None
        blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
        for i in range(5):
            if flow is None:
                flow, mask, feat = blocks[i](
                    mx.concatenate(
                        [img0[..., :3], img1[..., :3], f0, f1, timestep], axis=-1
                    ),
                    None,
                    scale=scale_list[i],
                )
            else:
                wf0 = warp(f0, flow[..., :2])
                wf1 = warp(f1, flow[..., 2:4])
                fd, m0, feat = blocks[i](
                    mx.concatenate(
                        [
                            warped_img0[..., :3],
                            warped_img1[..., :3],
                            wf0,
                            wf1,
                            timestep,
                            mask,
                            feat,
                        ],
                        axis=-1,
                    ),
                    flow,
                    scale=scale_list[i],
                )
                mask = m0
                flow = flow + fd
            mask_list.append(mask)
            flow_list.append(flow)
            warped_img0 = warp(img0, flow[..., :2])
            warped_img1 = warp(img1, flow[..., 2:4])
            merged.append((warped_img0, warped_img1))
        mask = mx.sigmoid(mask)
        merged_final = warped_img0 * mask + warped_img1 * (1 - mask)
        return flow_list, mask, merged_final


class RIFEModel:
    """RIFE 4.25 inference wrapper with padding and cropping."""

    def __init__(self, scale_list=(16, 8, 4, 2, 1), pad_to: int = 64) -> None:
        self.flownet = IFNet()
        self.scale_list = tuple(scale_list)
        self.pad_to = pad_to

    def inference(
        self,
        img0: mx.array,
        img1: mx.array,
        timestep: float = 0.5,
        scale: float = 1.0,
    ) -> mx.array:
        """Interpolate between NHWC [N, H, W, 3] frames in [0, 1]."""
        _, h, w, _ = img0.shape
        pad = max(self.pad_to, int(round(self.pad_to / scale)))
        ph = ((h - 1) // pad + 1) * pad
        pw = ((w - 1) // pad + 1) * pad
        padding = [(0, 0), (0, ph - h), (0, pw - w), (0, 0)]
        i0 = mx.pad(img0, padding)
        i1 = mx.pad(img1, padding)

        scale_list = tuple(s / scale for s in self.scale_list)
        x = mx.concatenate([i0, i1], axis=-1)
        _, _, merged = self.flownet(x, timestep, scale_list)
        return merged[:, :h, :w, :]
