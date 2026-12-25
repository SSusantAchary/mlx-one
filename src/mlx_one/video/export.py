"""MP4 export and probing for native video generation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import numpy as np


class VideoExportError(RuntimeError):
    """MP4 encoding or probing failed."""


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise VideoExportError(f"{name} is required for MP4 export")
    return path


def frames_to_uint8(frames) -> np.ndarray:
    """Convert [T, H, W, 3] frames in [-1, 1] or [0, 1] to uint8 RGB."""
    array = np.asarray(frames)
    if array.ndim != 4 or array.shape[-1] != 3:
        raise VideoExportError(f"expected [T, H, W, 3] frames, got {array.shape}")
    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)
    array = array.astype(np.float32)
    if not np.isfinite(array).all():
        raise VideoExportError("decoded frames contain non-finite values")
    if array.size and array.min() < 0.0:
        array = (array + 1.0) / 2.0
    array = np.clip(array, 0.0, 1.0)
    return np.ascontiguousarray(np.rint(array * 255.0).astype(np.uint8))


def export_mp4(
    frames,
    output_path: str | Path,
    *,
    fps: int,
    crf: int = 18,
    preset: str = "fast",
    codec: str = "libx264",
) -> dict:
    """Encode RGB frames to an MP4 atomically and return clip metadata."""
    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    pixels = frames_to_uint8(frames)
    count, height, width, _ = pixels.shape
    if count < 1 or width < 1 or height < 1:
        raise VideoExportError("cannot export an empty video")
    ffmpeg = _require_tool("ffmpeg")
    temp_path = output.parent / f".{output.stem}.{uuid.uuid4().hex}.tmp.mp4"
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        codec,
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-movflags",
        "+faststart",
        str(temp_path),
    ]
    try:
        process = subprocess.run(
            command,
            input=pixels.tobytes(),
            capture_output=True,
            check=False,
        )
        if process.returncode != 0:
            message = process.stderr.decode("utf-8", errors="replace").strip()
            raise VideoExportError(f"ffmpeg failed: {message}")
        os.replace(temp_path, output)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    metadata = {
        "path": str(output),
        "width": width,
        "height": height,
        "frames": count,
        "fps": fps,
        "duration_seconds": count / fps,
        "codec": codec,
        "pix_fmt": "yuv420p",
    }
    probed = probe_mp4(output)
    if probed is not None:
        metadata["probe"] = probed
    return metadata


def probe_mp4(path: str | Path) -> dict | None:
    """Return decoded stream metadata from ffprobe when available."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate,codec_name,pix_fmt",
        "-of",
        "json",
        str(path),
    ]
    process = subprocess.run(command, capture_output=True, check=False)
    if process.returncode != 0:
        return None
    try:
        streams = json.loads(process.stdout.decode("utf-8")).get("streams", [])
    except json.JSONDecodeError:
        return None
    if not streams:
        return None
    stream = streams[0]
    result = {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "codec": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "r_frame_rate": stream.get("r_frame_rate"),
        "avg_frame_rate": stream.get("avg_frame_rate"),
    }
    if stream.get("nb_frames") not in (None, "N/A"):
        result["frames"] = int(stream["nb_frames"])
    return result
