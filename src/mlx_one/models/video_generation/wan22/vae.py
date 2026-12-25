"""Wan 2.2 TI2V 5B 48-channel 3D VAE."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from ..wan21.vae_layers import CACHE_T, CausalConv3d


class RMSNorm(nn.Module):
    """Channel-wise L2 normalization with a learned scale, matching Wan's RMS_norm."""

    def __init__(self, dim: int, eps: float = 1e-12):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x):
        x_float = x.astype(mx.float32)
        norm = mx.sqrt(mx.sum(mx.square(x_float), axis=-1, keepdims=True) + self.eps)
        y = x_float / norm * math.sqrt(self.dim)
        return (y * self.weight).astype(x.dtype)


class ZeroPad2d(nn.Module):
    def __init__(self, padding: tuple[int, int, int, int]):
        super().__init__()
        self.padding = padding

    def __call__(self, x):
        left, right, top, bottom = self.padding
        return mx.pad(x, [(0, 0), (top, bottom), (left, right), (0, 0)])


class Resample(nn.Module):
    def __init__(self, dim: int, mode: str):
        assert mode in (
            "upsample2d",
            "upsample3d",
            "downsample2d",
            "downsample3d",
        )
        super().__init__()
        self.dim = dim
        self.mode = mode
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest"),
                nn.Conv2d(dim, dim, 3, padding=1, bias=True),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest"),
                nn.Conv2d(dim, dim, 3, padding=1, bias=True),
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=2, padding=0, bias=True),
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=2, padding=0, bias=True),
            )
            self.time_conv = CausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )

    def __call__(self, x, feat_cache=None, feat_idx=None):
        b, t, h, w, c = x.shape
        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, -CACHE_T:, :, :, :]
                if (
                    cache_x.shape[1] < 2
                    and feat_cache[idx] is not None
                    and feat_cache[idx] != "Rep"
                ):
                    cache_x = mx.concatenate(
                        [feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1
                    )
                if cache_x.shape[1] < 2 and feat_cache[idx] == "Rep":
                    cache_x = mx.concatenate([mx.zeros_like(cache_x), cache_x], axis=1)
                if feat_cache[idx] == "Rep":
                    x = self.time_conv(x)
                else:
                    x = self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = x.reshape(b, t, h, w, 2, c)
                x = x.transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)

        t = x.shape[1]
        x = x.reshape(b * t, h, w, c)
        for layer in self.resample.layers:
            x = layer(x)
        x = x.reshape(b, t, x.shape[1], x.shape[2], x.shape[3])

        if self.mode == "downsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x
                feat_idx[0] += 1
            else:
                cache_x = x[:, -1:, :, :, :]
                x = self.time_conv(
                    mx.concatenate([feat_cache[idx][:, -1:, :, :, :], x], axis=1)
                )
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.residual = nn.Sequential(
            RMSNorm(in_dim),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMSNorm(out_dim),
            nn.SiLU(),
            nn.Identity(),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else None

    def __call__(self, x, feat_cache=None, feat_idx=None):
        h = self.shortcut(x) if self.shortcut is not None else x
        for layer in self.residual.layers:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, -CACHE_T:, :, :, :]
                if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
                    cache_x = mx.concatenate(
                        [feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class AttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, bias=True)
        self.proj = nn.Conv2d(dim, dim, 1, bias=True)

    def __call__(self, x):
        identity = x
        b, t, h, w, c = x.shape
        x = x.reshape(b * t, h, w, c)
        x = self.norm(x)
        qkv = self.to_qkv(x)
        qkv = qkv.reshape(b * t, h * w, 3, c)
        q, k, v = qkv[:, :, 0, :], qkv[:, :, 1, :], qkv[:, :, 2, :]
        q = q.reshape(b * t, 1, h * w, c)
        k = k.reshape(b * t, 1, h * w, c)
        v = v.reshape(b * t, 1, h * w, c)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=c**-0.5)
        attn = attn.squeeze(1).reshape(b * t, h, w, c)
        out = self.proj(attn)
        out = out.reshape(b, t, h, w, c)
        return out + identity


def patchify(x, patch_size: int = 2):
    if patch_size == 1:
        return x
    b, f, h, w, c = x.shape
    q = r = patch_size
    x = x.reshape(b, f, h // q, q, w // r, r, c)
    x = x.transpose(0, 1, 2, 4, 6, 5, 3)
    return x.reshape(b, f, h // q, w // r, c * q * r)


def unpatchify(x, patch_size: int = 2):
    if patch_size == 1:
        return x
    b, f, h, w, c = x.shape
    q = r = patch_size
    x = x.reshape(b, f, h, w, c // (q * r), r, q)
    x = x.transpose(0, 1, 2, 6, 3, 5, 4)
    return x.reshape(b, f, h * q, w * r, c // (q * r))


class AvgDown3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def __call__(self, x):
        pad_t = (self.factor_t - x.shape[1] % self.factor_t) % self.factor_t
        if pad_t:
            x = mx.pad(x, [(0, 0), (pad_t, 0), (0, 0), (0, 0), (0, 0)])
        b, t, h, w, c = x.shape
        ft, fs = self.factor_t, self.factor_s
        x = x.reshape(b, t // ft, ft, h // fs, fs, w // fs, fs, c)
        x = x.transpose(0, 1, 3, 5, 7, 2, 4, 6)
        x = x.reshape(b, t // ft, h // fs, w // fs, self.out_channels, self.group_size)
        return mx.mean(x, axis=-1)


class DupUp3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def __call__(self, x, first_chunk: bool = False):
        x = mx.repeat(x, self.repeats, axis=-1)
        b, t, h, w, _ = x.shape
        ft, fs = self.factor_t, self.factor_s
        x = x.reshape(b, t, h, w, self.out_channels, ft, fs, fs)
        x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)
        x = x.reshape(b, t * ft, h * fs, w * fs, self.out_channels)
        if first_chunk:
            x = x[:, ft - 1 :, :, :, :]
        return x


class Down_ResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        mult: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
    ):
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        downsamples = []
        for _ in range(mult):
            downsamples.append(ResidualBlock(in_dim, out_dim))
            in_dim = out_dim
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            downsamples.append(Resample(out_dim, mode=mode))
        self.downsamples = nn.Sequential(*downsamples)

    def __call__(self, x, feat_cache=None, feat_idx=None):
        x_copy = x
        for module in self.downsamples.layers:
            x = module(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_copy)


class Up_ResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        mult: int,
        temperal_upsample: bool = False,
        up_flag: bool = False,
    ):
        super().__init__()
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None
        upsamples = []
        for _ in range(mult):
            upsamples.append(ResidualBlock(in_dim, out_dim))
            in_dim = out_dim
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            upsamples.append(Resample(out_dim, mode=mode))
        self.upsamples = nn.Sequential(*upsamples)

    def __call__(self, x, feat_cache=None, feat_idx=None, first_chunk: bool = False):
        x_main = x
        for module in self.upsamples.layers:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            x_shortcut = self.avg_shortcut(x, first_chunk)
            return x_main + x_shortcut
        return x_main


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 160,
        z_dim: int = 48,
        dim_mult: list[int] | None = None,
        num_res_blocks: int = 2,
        attn_scales: list[float] | None = None,
        temperal_downsample: list[bool] | None = None,
    ):
        super().__init__()
        if dim_mult is None:
            dim_mult = [1, 2, 4, 4]
        if attn_scales is None:
            attn_scales = []
        if temperal_downsample is None:
            temperal_downsample = [False, True, True]
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.temperal_downsample = temperal_downsample

        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)

        downsamples = []
        for i, (in_dim, out_dim) in enumerate(
            zip(dims[:-1], dims[1:], strict=True)
        ):
            t_down_flag = (
                temperal_downsample[i] if i < len(temperal_downsample) else False
            )
            downsamples.append(
                Down_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    mult=num_res_blocks,
                    temperal_downsample=t_down_flag,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
            scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        self.middle = nn.Sequential(
            ResidualBlock(dims[-1], dims[-1]),
            AttentionBlock(dims[-1]),
            ResidualBlock(dims[-1], dims[-1]),
        )
        self.head = nn.Sequential(
            RMSNorm(dims[-1]),
            nn.SiLU(),
            CausalConv3d(dims[-1], z_dim, 3, padding=1),
        )

    def __call__(self, x, feat_cache=None, feat_idx=None):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, -CACHE_T:, :, :, :]
            if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
                cache_x = mx.concatenate(
                    [feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.downsamples.layers:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.middle.layers:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.head.layers:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, -CACHE_T:, :, :, :]
                if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
                    cache_x = mx.concatenate(
                        [feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        z_dim: int = 48,
        dim_mult: list[int] | None = None,
        num_res_blocks: int = 2,
        attn_scales: list[float] | None = None,
        temperal_upsample: list[bool] | None = None,
    ):
        super().__init__()
        if dim_mult is None:
            dim_mult = [1, 2, 4, 4]
        if attn_scales is None:
            attn_scales = []
        if temperal_upsample is None:
            temperal_upsample = [True, True, False]
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.temperal_upsample = temperal_upsample

        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0]),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0]),
        )
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(
            zip(dims[:-1], dims[1:], strict=True)
        ):
            t_up_flag = (
                temperal_upsample[i] if i < len(temperal_upsample) else False
            )
            upsamples.append(
                Up_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    mult=num_res_blocks + 1,
                    temperal_upsample=t_up_flag,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)
        self.head = nn.Sequential(
            RMSNorm(dims[-1]),
            nn.SiLU(),
            CausalConv3d(dims[-1], 12, 3, padding=1),
        )

    def __call__(self, x, feat_cache=None, feat_idx=None, first_chunk: bool = False):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, -CACHE_T:, :, :, :]
            if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
                cache_x = mx.concatenate(
                    [feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.middle.layers:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.upsamples.layers:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, first_chunk)
            else:
                x = layer(x)

        for layer in self.head.layers:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, -CACHE_T:, :, :, :]
                if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
                    cache_x = mx.concatenate(
                        [feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


def _count_causal_convs(module) -> int:
    return sum(isinstance(item, CausalConv3d) for item in module.modules())


class Wan22VAE(nn.Module):
    """Wan 2.2 TI2V 5B VAE with 48-channel latents and 2x2 patchify."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder3d(dim=160, z_dim=96)
        self.conv1 = CausalConv3d(96, 96, 1)
        self.conv2 = CausalConv3d(48, 48, 1)
        self.decoder = Decoder3d(dim=256, z_dim=48)
        self.z_dim = 48
        self.mean = mx.array(
            [
                -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
                -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
                -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
                -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
                -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
                0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
            ]
        )
        self.std = mx.array(
            [
                0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
                0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
                0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
                0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
                0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
                0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
            ]
        )
        self._enc_cache_slots = _count_causal_convs(self.encoder)
        self._dec_cache_slots = _count_causal_convs(self.decoder)

    def encode(self, x: mx.array) -> mx.array:
        x = patchify(x[None], 2)
        t = x.shape[1]
        iterations = 1 + (t - 1) // 4
        feat_cache = [None] * self._enc_cache_slots
        feat_idx = [0]
        out = None
        for i in range(iterations):
            feat_idx[0] = 0
            if i == 0:
                out = self.encoder(x[:, :1], feat_cache, feat_idx)
            else:
                out_ = self.encoder(x[:, 1 + 4 * (i - 1) : 1 + 4 * i], feat_cache, feat_idx)
                out = mx.concatenate([out, out_], axis=1)
        out = self.conv1(out)
        mu, _ = mx.split(out, 2, axis=-1)
        mu = (mu - self.mean) / self.std
        return mu[0]

    def decode(self, z: mx.array) -> mx.array:
        z = z[None]
        z = z * self.std + self.mean
        iterations = z.shape[1]
        x = self.conv2(z)
        feat_cache = [None] * self._dec_cache_slots
        feat_idx = [0]
        out = None
        for i in range(iterations):
            feat_idx[0] = 0
            if i == 0:
                out = self.decoder(
                    x[:, i : i + 1], feat_cache, feat_idx, first_chunk=True
                )
            else:
                out_ = self.decoder(x[:, i : i + 1], feat_cache, feat_idx)
                out = mx.concatenate([out, out_], axis=1)
        out = unpatchify(out, 2)
        return mx.clip(out[0], -1.0, 1.0)
