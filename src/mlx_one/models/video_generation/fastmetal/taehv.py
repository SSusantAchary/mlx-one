"""Native MLX TAEHV decoder for FastMetal checkpoints."""

from __future__ import annotations

import hashlib
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from mlx_one.video.checkpoint import load_pth_dict

TAEW2_1_URL = "https://raw.githubusercontent.com/madebyollin/taehv/main/taew2_1.pth"
TAEW2_2_URL = (
    "https://raw.githubusercontent.com/madebyollin/taehv/"
    "563f40bdc820ed86bcad72ea515ee48f06bd22ec/taew2_2.pth"
)
TAEW2_1_SHA256 = "d26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e"
TAEW2_2_SHA256 = "d053e216ca50e2bb837bbcd79b85f0366bea00e5938025572382a773b74c559a"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(path: Path, expected: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"TAEHV checkpoint at {path} failed sha256 verification "
            f"(expected {expected}, got {actual})"
        )


def ensure_taehv_checkpoint(
    *,
    z_dim: int,
    checkpoint_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    offline: bool = False,
) -> Path:
    """Return a verified TAEHV checkpoint for 16- or 48-channel latents."""
    if checkpoint_path is not None:
        path = Path(checkpoint_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"TAEHV checkpoint not found: {path}")
        return path
    if z_dim == 16:
        name, url, expected = "taew2_1.pth", TAEW2_1_URL, TAEW2_1_SHA256
    elif z_dim == 48:
        name, url, expected = "taew2_2.pth", TAEW2_2_URL, TAEW2_2_SHA256
    else:
        raise ValueError(f"No TAEHV checkpoint mapped for z_dim={z_dim} (supported: 16, 48)")
    root = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else Path.home() / ".cache" / "mlx-one" / "video" / "taehv"
    )
    path = root / name
    if not path.is_file():
        if offline:
            raise FileNotFoundError(
                f"TAEHV checkpoint {name} is not cached at {path} and offline mode is enabled"
            )
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=root, prefix=f".{name}.", suffix=".tmp", delete=False
        ) as handle:
            temp_path = Path(handle.name)
        try:
            urllib.request.urlretrieve(url, temp_path)
            _verify(temp_path, expected)
            temp_path.replace(path)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    else:
        _verify(path, expected)
    return path


def _mlx_conv2d(x, weight, bias, *, stride: int = 1):
    import mlx.core as mx

    y = mx.conv2d(
        x.transpose(0, 2, 3, 1),
        weight.transpose(0, 2, 3, 1),
        stride=stride,
        padding=1,
    )
    y = y.transpose(0, 3, 1, 2)
    if bias is not None:
        y = y + bias.reshape(1, -1, 1, 1)
    return y


def _mlx_conv2d_1x1(x, weight, bias=None):
    import mlx.core as mx

    y = mx.conv2d(
        x.transpose(0, 2, 3, 1),
        weight.transpose(0, 2, 3, 1),
        stride=1,
        padding=0,
    )
    y = y.transpose(0, 3, 1, 2)
    if bias is not None:
        y = y + bias.reshape(1, -1, 1, 1)
    return y


class MLXTAEHVDecoder:
    """MLX port of the TAEHV decoder with temporal memory blocks."""

    def __init__(self, checkpoint_path: str | Path, *, z_dim: int):
        self.checkpoint_path = Path(checkpoint_path)
        self.latent_channels = z_dim
        self.patch_size = 2 if z_dim == 48 else 1
        self.image_channels = 3
        self.frames_to_trim = 3
        self.weights = load_pth_dict(self.checkpoint_path, dtype=None)
        self._n_f = [256, 128, 64, 64]

    def decode_ntchw(self, latents_ntchw):
        import mlx.core as mx

        x = latents_ntchw
        n, t, c, h, w = x.shape
        if c != self.latent_channels:
            raise ValueError(f"expected C={self.latent_channels}, got {c}")
        x = x.reshape(n * t, c, h, w)
        x = self._run_decoder_parallel(x, n=n)
        if self.patch_size > 1:
            p = self.patch_size
            nt, _, hh, ww = x.shape
            x = x.reshape(nt, self.image_channels, p, p, hh, ww)
            x = x.transpose(0, 1, 4, 2, 5, 3).reshape(
                nt, self.image_channels, hh * p, ww * p
            )
        _, c_out, hh, ww = x.shape
        t_out = x.shape[0] // n
        x = x.reshape(n, t_out, c_out, hh, ww)
        if self.frames_to_trim > 0 and t_out > self.frames_to_trim:
            x = x[:, self.frames_to_trim:]
        return mx.clip(x, 0.0, 1.0)

    def _run_decoder_parallel(self, x, *, n: int):
        import mlx.core as mx

        w = self.weights

        def memblock(base: int, xx, past):
            cat = mx.concatenate([xx, past], axis=1)
            h = _mlx_conv2d(
                cat, w[f"decoder.{base}.conv.0.weight"], w.get(f"decoder.{base}.conv.0.bias")
            )
            h = mx.maximum(h, 0.0)
            h = _mlx_conv2d(
                h, w[f"decoder.{base}.conv.2.weight"], w.get(f"decoder.{base}.conv.2.bias")
            )
            h = mx.maximum(h, 0.0)
            h = _mlx_conv2d(
                h, w[f"decoder.{base}.conv.4.weight"], w.get(f"decoder.{base}.conv.4.bias")
            )
            skip_key = f"decoder.{base}.skip.weight"
            skip = _mlx_conv2d_1x1(xx, w[skip_key], None) if skip_key in w else xx
            return mx.maximum(h + skip, 0.0)

        def upsample2(xx):
            nt, c, h, ww = xx.shape
            xx = xx.reshape(nt, c, h, 1, ww, 1)
            xx = mx.broadcast_to(xx, (nt, c, h, 2, ww, 2))
            return xx.reshape(nt, c, h * 2, ww * 2)

        def tgrow(base: int, xx, stride: int):
            wt = w[f"decoder.{base}.conv.weight"]
            out_ch = int(xx.shape[1]) * stride
            if int(wt.shape[0]) > out_ch:
                wt = wt[-out_ch:]
            y = _mlx_conv2d_1x1(xx, wt, None)
            if stride == 1:
                return y
            nt, c, h, ww = y.shape
            c_in = c // stride
            y = y.reshape(nt, stride, c_in, h, ww)
            return y.reshape(nt * stride, c_in, h, ww)

        def mem_past(xx):
            nt, c, h, ww = xx.shape
            t_cur = nt // n
            x_ = xx.reshape(n, t_cur, c, h, ww)
            past = mx.concatenate([mx.zeros_like(x_[:, :1]), x_[:, :-1]], axis=1)
            return past.reshape(nt, c, h, ww)

        x = mx.tanh(x / 3.0) * 3.0
        x = _mlx_conv2d(x, w["decoder.1.weight"], w.get("decoder.1.bias"))
        x = mx.maximum(x, 0.0)
        for mem_idx in (3, 4, 5):
            x = memblock(mem_idx, x, mem_past(x))
        x = upsample2(x)
        x = tgrow(7, x, 1)
        x = _mlx_conv2d(x, w["decoder.8.weight"], w.get("decoder.8.bias"))
        for mem_idx in (9, 10, 11):
            x = memblock(mem_idx, x, mem_past(x))
        x = upsample2(x)
        x = tgrow(13, x, 2)
        x = _mlx_conv2d(x, w["decoder.14.weight"], w.get("decoder.14.bias"))
        for mem_idx in (15, 16, 17):
            x = memblock(mem_idx, x, mem_past(x))
        x = upsample2(x)
        x = tgrow(19, x, 2)
        x = _mlx_conv2d(x, w["decoder.20.weight"], w.get("decoder.20.bias"))
        x = mx.maximum(x, 0.0)
        x = _mlx_conv2d(x, w["decoder.22.weight"], w.get("decoder.22.bias"))
        return x


def decode_latents_taehv(
    latents,
    *,
    z_dim: int | None = None,
    checkpoint_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    offline: bool = False,
):
    """Decode [F, H, W, C] or [1, C, F, H, W] latents to [T, H, W, 3] frames."""
    import mlx.core as mx

    if latents.ndim == 5:
        if latents.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got {latents.shape[0]}")
        latents = latents[0].transpose(1, 2, 3, 0)
    elif latents.ndim != 4:
        raise ValueError(f"expected [F, H, W, C] or [1, C, F, H, W], got {latents.shape}")
    channels = int(latents.shape[-1]) if z_dim is None else z_dim
    path = ensure_taehv_checkpoint(
        z_dim=channels,
        checkpoint_path=checkpoint_path,
        cache_dir=cache_dir,
        offline=offline,
    )
    decoder = MLXTAEHVDecoder(path, z_dim=channels)
    x = latents.transpose(3, 0, 1, 2)[None]
    x = x.transpose(0, 2, 1, 3, 4)
    out = decoder.decode_ntchw(x)
    mx.eval(out)
    return out[0].transpose(0, 2, 3, 1)


def decode_latents_taehv_np(
    latents_np: np.ndarray,
    *,
    z_dim: int | None = None,
    checkpoint_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    offline: bool = False,
) -> np.ndarray:
    """Decode [B, C, T, H, W] latents to [B, T, H, W, 3] frames in [0, 1]."""
    import mlx.core as mx

    if latents_np.ndim != 5:
        raise ValueError(f"expected [B, C, T, H, W], got {latents_np.shape}")
    channels = latents_np.shape[1] if z_dim is None else z_dim
    path = ensure_taehv_checkpoint(
        z_dim=channels,
        checkpoint_path=checkpoint_path,
        cache_dir=cache_dir,
        offline=offline,
    )
    decoder = MLXTAEHVDecoder(path, z_dim=channels)
    x = mx.array(latents_np.transpose(0, 2, 1, 3, 4).astype(np.float32))
    out = decoder.decode_ntchw(x)
    mx.eval(out)
    return np.array(out).transpose(0, 1, 3, 4, 2)
