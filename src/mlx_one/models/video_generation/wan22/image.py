"""Wan 2.2 TI2V 5B image preprocessing and I2V conditioning helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PreparedImage:
    """Preprocessed RGB image in [-1, 1] with channels-last layout."""

    pixels: np.ndarray
    width: int
    height: int
    source_width: int
    source_height: int


def best_output_size(
    w: int,
    h: int,
    dw: int,
    dh: int,
    expected_area: int,
) -> tuple[int, int]:
    """Match the official Wan 2.2 aspect-ratio-aware output sizing."""
    ratio = w / h
    ow = (expected_area * ratio) ** 0.5
    oh = expected_area / ow

    ow1 = int(ow // dw * dw)
    oh1 = int(expected_area / ow1 // dh * dh)
    if ow1 % dw or oh1 % dh or ow1 * oh1 > expected_area:
        raise ValueError(
            f"invalid aligned output size {ow1}x{oh1} for area {expected_area}"
        )
    ratio1 = ow1 / oh1

    oh2 = int(oh // dh * dh)
    ow2 = int(expected_area / oh2 // dw * dw)
    if ow2 % dw or oh2 % dh or ow2 * oh2 > expected_area:
        raise ValueError(
            f"invalid aligned output size {ow2}x{oh2} for area {expected_area}"
        )
    ratio2 = ow2 / oh2

    if max(ratio / ratio1, ratio1 / ratio) < max(ratio / ratio2, ratio2 / ratio):
        return ow1, oh1
    return ow2, oh2


def preprocess_image(
    image_path: str | Path,
    *,
    max_area: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    vae_stride: tuple[int, int, int] = (4, 16, 16),
) -> PreparedImage:
    """Resize, center-crop, RGB-convert, and normalize an input image."""
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise ValueError(f"input image does not exist: {path}")
    with Image.open(path) as source:
        img = source.convert("RGB")
    iw, ih = img.size
    dw = patch_size[2] * vae_stride[2]
    dh = patch_size[1] * vae_stride[1]
    ow, oh = best_output_size(iw, ih, dw, dh, max_area)

    scale = max(ow / iw, oh / ih)
    resized = img.resize(
        (round(iw * scale), round(ih * scale)), Image.LANCZOS
    )
    x1 = (resized.width - ow) // 2
    y1 = (resized.height - oh) // 2
    cropped = resized.crop((x1, y1, x1 + ow, y1 + oh))
    if cropped.width != ow or cropped.height != oh:
        raise ValueError(
            f"center crop produced {cropped.width}x{cropped.height}, "
            f"expected {ow}x{oh}"
        )

    array = np.asarray(cropped, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    pixels = np.ascontiguousarray(array[None, ...])
    return PreparedImage(
        pixels=pixels,
        width=ow,
        height=oh,
        source_width=iw,
        source_height=ih,
    )


def build_i2v_mask(latent_shape: tuple[int, int, int, int]):
    """Return the first-frame conditioning mask [C, T, H, W]."""
    import mlx.core as mx

    channels, frames, height, width = latent_shape
    mask = mx.ones((channels, frames, height, width), dtype=mx.float32)
    if frames > 0:
        mask[:, 0, :, :] = 0.0
    return mask
