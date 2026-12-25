"""Focused Wan 2.2 TI2V 5B T2V wiring tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from mlx_one import VideoGenerator
from mlx_one.video import VideoRequest
from mlx_one.video.checkpoint import CheckpointError
from mlx_one.video.profiles import video_profile

WAN22 = "Wan-AI/Wan2.2-TI2V-5B"
WAN21 = "Wan-AI/Wan2.1-T2V-1.3B"
FASTMETAL = "FastVideo/FastMetal-1.3B-QAD"


def _write_config(root: Path, **overrides) -> None:
    data = {
        "model_type": "ti2v",
        "dim": 3072,
        "ffn_dim": 14336,
        "freq_dim": 256,
        "in_dim": 48,
        "out_dim": 48,
        "num_heads": 24,
        "num_layers": 30,
        "text_len": 512,
        "eps": 1e-6,
    }
    data.update(overrides)
    (root / "config.json").write_text(json.dumps(data), encoding="utf-8")


def test_wan22_config_from_checkpoint_and_geometry(tmp_path):
    from mlx_one.models.video_generation.wan22.config import Wan22Config

    _write_config(tmp_path)
    config = Wan22Config.from_checkpoint(tmp_path)
    assert config.latent_shape(832, 480, 5) == (48, 2, 30, 52)
    assert config.seq_len(832, 480, 5) == 780
    config.validate_geometry(832, 480, 5)
    with pytest.raises(ValueError, match="multiple of 32"):
        config.validate_geometry(816, 480, 5)
    with pytest.raises(ValueError, match="4n\\+1"):
        config.validate_geometry(832, 480, 6)

    _write_config(tmp_path, dim=5120)
    with pytest.raises(CheckpointError, match="dim"):
        Wan22Config.from_checkpoint(tmp_path)


def test_wan22_vae_resample_shapes():
    import mlx.core as mx

    from mlx_one.models.video_generation.wan22.vae import Resample

    x = mx.zeros((1, 1, 4, 4, 8), dtype=mx.float32)
    up2d = Resample(8, "upsample2d")
    assert tuple(up2d(x).shape) == (1, 1, 8, 8, 8)
    up3d = Resample(8, "upsample3d")
    assert tuple(up3d(x).shape) == (1, 1, 8, 8, 8)
    down2d = Resample(8, "downsample2d")
    assert tuple(down2d(mx.zeros((1, 1, 8, 8, 8), dtype=mx.float32)).shape) == (
        1,
        1,
        4,
        4,
        8,
    )


def test_wan22_model_tiny_forward():
    import mlx.core as mx

    from mlx_one.models.video_generation.wan22.config import Wan22Config
    from mlx_one.models.video_generation.wan22.model import Wan22Model

    config = Wan22Config(
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=1,
        in_dim=4,
        out_dim=4,
        vae_z_dim=4,
        patch_size=(1, 2, 2),
        text_dim=16,
        freq_dim=16,
        text_len=8,
    )
    model = Wan22Model(config)
    x = mx.zeros((4, 2, 4, 4), dtype=mx.float32)
    context = mx.zeros((8, 16), dtype=mx.float32)
    context_emb = model.embed_text([context])
    rope = model.prepare_rope([(2, 2, 2)])
    outputs = model(
        [x],
        t=mx.array([999.0], dtype=mx.float32),
        context=context_emb,
        seq_len=8,
        rope_cos_sin=rope,
    )
    assert tuple(outputs[0].shape) == (4, 2, 4, 4)
    assert outputs[0].dtype == mx.float32


def test_video_generator_from_pretrained_builds_wan22_pipeline(tmp_path, monkeypatch):
    profile = video_profile(WAN22)
    fake_checkpoint = SimpleNamespace(root=tmp_path, profile=profile)
    calls = {}

    def fake_resolve(profile_arg, checkpoint, *, offline=False, verify_digests=False):
        calls["resolve"] = (profile_arg, checkpoint, offline, verify_digests)
        return fake_checkpoint

    monkeypatch.setattr("mlx_one.video.engine.resolve_checkpoint", fake_resolve)

    import mlx_one.models.video_generation.wan22.config as config_module
    import mlx_one.models.video_generation.wan22.pipeline as pipeline_module

    class FakeConfig:
        @classmethod
        def from_checkpoint(cls, root):
            calls["config_root"] = root
            return "config"

    class FakePipeline:
        def __init__(self, checkpoint, config, *, dtype=None, compile=False):
            calls["pipeline"] = (checkpoint, config, dtype, compile)

    monkeypatch.setattr(config_module, "Wan22Config", FakeConfig)
    monkeypatch.setattr(pipeline_module, "Wan22Pipeline", FakePipeline)

    generator = VideoGenerator.from_pretrained(
        WAN22,
        checkpoint=tmp_path,
        offline=True,
        dtype="bf16",
        compile=True,
        verify_digests=True,
    )

    assert generator.profile == profile
    assert generator.checkpoint is fake_checkpoint
    assert isinstance(generator.pipeline, FakePipeline)
    assert calls["resolve"] == (profile, tmp_path, True, True)
    assert calls["config_root"] == tmp_path
    assert calls["pipeline"] == (fake_checkpoint, "config", "bf16", True)


def test_wan22_pipeline_t2v_stub_forwarding(tmp_path, monkeypatch):
    import mlx.core as mx

    from mlx_one.models.video_generation.wan22 import pipeline as pipeline_module
    from mlx_one.models.video_generation.wan22.config import Wan22Config

    profile = video_profile(WAN22)
    checkpoint = SimpleNamespace(root=Path("/tmp"), profile=profile)
    pipeline = pipeline_module.Wan22Pipeline(checkpoint, Wan22Config())
    calls = {"encode": 0, "denoise": 0, "decode": 0, "export": 0}

    def encode_texts(prompt, negative_prompt=""):
        calls["encode"] += 1
        return mx.zeros((512, 4096), dtype=mx.float32), mx.zeros(
            (512, 4096), dtype=mx.float32
        )

    def denoise(
        initial_latents,
        context,
        context_null,
        *,
        steps,
        guidance,
        shift,
        image_latent=None,
        i2v_mask=None,
        cancel=None,
        progress=None,
    ):
        calls["denoise"] += 1
        calls["latent_shape"] = tuple(initial_latents.shape)
        return initial_latents

    def decode(latents):
        calls["decode"] += 1
        return mx.zeros((5, 8, 8, 3), dtype=mx.float32)

    def fake_export(frames, output_path, *, fps, **kwargs):
        calls["export"] += 1
        path = Path(output_path)
        path.write_bytes(b"exported")
        return {
            "path": str(path),
            "width": 8,
            "height": 8,
            "frames": len(frames),
            "fps": fps,
            "duration_seconds": len(frames) / fps,
            "codec": "libx264",
            "pix_fmt": "yuv420p",
        }

    monkeypatch.setattr(pipeline, "encode_texts", encode_texts)
    monkeypatch.setattr(pipeline, "denoise", denoise)
    monkeypatch.setattr(pipeline, "decode", decode)
    monkeypatch.setattr(pipeline_module, "export_mp4", fake_export)
    monkeypatch.setattr(pipeline_module, "reset_peak_memory", lambda: None)
    monkeypatch.setattr(pipeline_module, "phase_peak_bytes", lambda baseline: 100)
    monkeypatch.setattr(pipeline_module, "active_memory_bytes", lambda: 10)
    monkeypatch.setattr(pipeline_module, "cached_memory_bytes", lambda: 0)
    monkeypatch.setattr(pipeline_module, "host_rss_peak_bytes", lambda: 1000)
    monkeypatch.setattr(pipeline_module, "current_rss_bytes", lambda: 500)
    monkeypatch.setattr(pipeline_module, "current_rss_source", lambda: "stub")
    monkeypatch.setattr(pipeline_module, "synchronize", lambda: None)
    monkeypatch.setattr(pipeline_module, "clear_cache", lambda: None)

    output = tmp_path / "clip.mp4"
    request = VideoRequest.create(
        profile,
        "a cat",
        width=64,
        height=64,
        frames=5,
        fps=24,
        steps=50,
        seed=42,
        output_path=output,
    )
    result = pipeline.generate(request)
    assert calls == {
        "encode": 1,
        "denoise": 1,
        "decode": 1,
        "export": 1,
        "latent_shape": (48, 2, 4, 4),
    }
    metadata = result.metadata
    assert metadata["latent_shape"] == [48, 2, 4, 4]
    assert metadata["seq_len"] == 8
    assert metadata["frames"] == 5
    assert metadata["fps"] == 24
    assert metadata["steps"] == 50
    assert metadata["precision"]["decoder"] == "float32"
    assert metadata["output_path"] == str(output)
    assert output.read_bytes() == b"exported"


def test_wan22_preprocess_image_and_best_output_size(tmp_path):
    from mlx_one.models.video_generation.wan22.image import (
        best_output_size,
        preprocess_image,
    )

    assert best_output_size(832, 480, 32, 32, 832 * 480) == (832, 480)
    image_path = tmp_path / "solid.png"
    Image.new("RGB", (100, 60), (255, 0, 128)).save(image_path)
    prepared = preprocess_image(image_path, max_area=832 * 480)
    assert prepared.width % 32 == 0
    assert prepared.height % 32 == 0
    assert prepared.pixels.shape == (1, prepared.height, prepared.width, 3)
    assert prepared.pixels.dtype == np.float32
    assert prepared.pixels.min() >= -1.0
    assert prepared.pixels.max() <= 1.0
    assert prepared.pixels[0, 0, 0, 0] == pytest.approx(1.0)
    assert prepared.pixels[0, 0, 0, 1] == pytest.approx(-1.0)
    assert prepared.pixels[0, 0, 0, 2] == pytest.approx(
        128 / 255.0 * 2.0 - 1.0, abs=1e-6
    )


def test_wan22_pipeline_i2v_conditioning_updates(monkeypatch):
    import mlx.core as mx

    from mlx_one.models.video_generation.wan22 import pipeline as pipeline_module
    from mlx_one.models.video_generation.wan22.config import Wan22Config
    from mlx_one.models.video_generation.wan22.image import build_i2v_mask

    profile = video_profile(WAN22)
    checkpoint = SimpleNamespace(root=Path("/tmp"), profile=profile)
    pipeline = pipeline_module.Wan22Pipeline(checkpoint, Wan22Config())

    class StubModel:
        def __init__(self):
            self.calls = []

        def embed_text(self, context):
            return mx.zeros((2, 512, 3072), dtype=mx.float32)

        def prepare_rope(self, grid_sizes):
            return (None, None)

        def __call__(self, x_list, *, t, context, seq_len, rope_cos_sin=None):
            self.calls.append((t, x_list[0]))
            return [mx.ones_like(x_list[0]), mx.ones_like(x_list[0])]

    stub = StubModel()
    monkeypatch.setattr(
        pipeline_module, "load_wan22_dit", lambda *args, **kwargs: stub
    )
    monkeypatch.setattr(pipeline_module, "clear_cache", lambda: None)

    shape = (48, 2, 4, 4)
    image_latent = mx.full((48, 1, 4, 4), 7.0, dtype=mx.float32)
    i2v_mask = build_i2v_mask(shape)
    noise = mx.zeros(shape, dtype=mx.float32)
    initial_latents = (1.0 - i2v_mask) * image_latent + i2v_mask * noise
    context = mx.zeros((512, 4096), dtype=mx.float32)
    context_null = mx.zeros((512, 4096), dtype=mx.float32)

    result = pipeline.denoise(
        initial_latents,
        context,
        context_null,
        steps=2,
        guidance=5.0,
        shift=5.0,
        image_latent=image_latent,
        i2v_mask=i2v_mask,
    )

    assert len(stub.calls) == 2
    first_t, first_x = stub.calls[0]
    second_t, second_x = stub.calls[1]
    assert first_t.shape == (2, 8)
    assert second_t.shape == (2, 8)
    assert np.allclose(np.array(first_t[0, :4]), 0.0)
    assert np.allclose(np.array(second_t[0, :4]), 0.0)
    assert np.allclose(np.array(first_t[0, 4:]), float(first_t[0, 4]))
    assert np.allclose(np.array(second_t[0, 4:]), float(second_t[0, 4]))
    assert np.allclose(np.array(first_t[0]), np.array(first_t[1]))
    assert np.allclose(np.array(second_t[0]), np.array(second_t[1]))
    assert float(first_t[0, 4]) != float(second_t[0, 4])
    assert np.allclose(np.array(first_x[:, 0]), 7.0)
    assert np.allclose(np.array(second_x[:, 0]), 7.0)
    assert np.allclose(np.array(result[:, 0]), 7.0)


def test_wan22_pipeline_encode_image_transposes_latent(monkeypatch):
    import mlx.core as mx

    from mlx_one.models.video_generation.wan22 import pipeline as pipeline_module
    from mlx_one.models.video_generation.wan22.config import Wan22Config
    from mlx_one.models.video_generation.wan22.image import PreparedImage

    profile = video_profile(WAN22)
    checkpoint = SimpleNamespace(root=Path("/tmp"), profile=profile)
    pipeline = pipeline_module.Wan22Pipeline(checkpoint, Wan22Config())
    calls = {}

    class StubVAE:
        def encode(self, pixels):
            calls["shape"] = tuple(pixels.shape)
            return mx.zeros((1, 4, 4, 48), dtype=mx.float32)

    monkeypatch.setattr(
        pipeline_module, "load_wan22_vae", lambda *args, **kwargs: StubVAE()
    )
    monkeypatch.setattr(pipeline_module, "clear_cache", lambda: None)
    prepared = PreparedImage(
        pixels=np.zeros((1, 64, 64, 3), dtype=np.float32),
        width=64,
        height=64,
        source_width=64,
        source_height=64,
    )
    latent = pipeline.encode_image(prepared)
    assert calls["shape"] == (1, 64, 64, 3)
    assert tuple(latent.shape) == (48, 1, 4, 4)


def test_wan22_pipeline_i2v_stub_forwarding(tmp_path, monkeypatch):
    import mlx.core as mx

    from mlx_one.models.video_generation.wan22 import pipeline as pipeline_module
    from mlx_one.models.video_generation.wan22.config import Wan22Config

    profile = video_profile(WAN22)
    checkpoint = SimpleNamespace(root=Path("/tmp"), profile=profile)
    pipeline = pipeline_module.Wan22Pipeline(checkpoint, Wan22Config())
    image_path = tmp_path / "input.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(image_path)
    calls = {"encode": 0, "image": 0, "denoise": 0, "decode": 0, "export": 0}

    def encode_texts(prompt, negative_prompt=""):
        calls["encode"] += 1
        return mx.zeros((512, 4096), dtype=mx.float32), mx.zeros(
            (512, 4096), dtype=mx.float32
        )

    def encode_image(prepared):
        calls["image"] += 1
        calls["image_shape"] = tuple(prepared.pixels.shape)
        return mx.zeros((48, 1, 4, 4), dtype=mx.float32)

    def denoise(
        initial_latents,
        context,
        context_null,
        *,
        steps,
        guidance,
        shift,
        image_latent=None,
        i2v_mask=None,
        cancel=None,
        progress=None,
    ):
        calls["denoise"] += 1
        calls["latent_shape"] = tuple(initial_latents.shape)
        calls["image_latent_shape"] = tuple(image_latent.shape)
        calls["i2v_mask_shape"] = tuple(i2v_mask.shape)
        return initial_latents

    def decode(latents):
        calls["decode"] += 1
        return mx.zeros((5, 8, 8, 3), dtype=mx.float32)

    def fake_export(frames, output_path, *, fps, **kwargs):
        calls["export"] += 1
        path = Path(output_path)
        path.write_bytes(b"exported")
        return {
            "path": str(path),
            "width": 8,
            "height": 8,
            "frames": len(frames),
            "fps": fps,
            "duration_seconds": len(frames) / fps,
            "codec": "libx264",
            "pix_fmt": "yuv420p",
        }

    monkeypatch.setattr(pipeline, "encode_texts", encode_texts)
    monkeypatch.setattr(pipeline, "encode_image", encode_image)
    monkeypatch.setattr(pipeline, "denoise", denoise)
    monkeypatch.setattr(pipeline, "decode", decode)
    monkeypatch.setattr(pipeline_module, "export_mp4", fake_export)
    monkeypatch.setattr(pipeline_module, "reset_peak_memory", lambda: None)
    monkeypatch.setattr(pipeline_module, "phase_peak_bytes", lambda baseline: 100)
    monkeypatch.setattr(pipeline_module, "active_memory_bytes", lambda: 10)
    monkeypatch.setattr(pipeline_module, "cached_memory_bytes", lambda: 0)
    monkeypatch.setattr(pipeline_module, "host_rss_peak_bytes", lambda: 1000)
    monkeypatch.setattr(pipeline_module, "current_rss_bytes", lambda: 500)
    monkeypatch.setattr(pipeline_module, "current_rss_source", lambda: "stub")
    monkeypatch.setattr(pipeline_module, "synchronize", lambda: None)
    monkeypatch.setattr(pipeline_module, "clear_cache", lambda: None)

    output = tmp_path / "clip.mp4"
    request = VideoRequest.create(
        profile,
        "a cat",
        width=64,
        height=64,
        frames=5,
        fps=24,
        steps=50,
        seed=42,
        image=image_path,
        output_path=output,
    )
    events = []
    result = pipeline.generate(request, progress=events.append)
    assert calls == {
        "encode": 1,
        "image": 1,
        "image_shape": (1, 64, 64, 3),
        "denoise": 1,
        "latent_shape": (48, 2, 4, 4),
        "image_latent_shape": (48, 1, 4, 4),
        "i2v_mask_shape": (48, 2, 4, 4),
        "decode": 1,
        "export": 1,
    }
    assert [event["stage"] for event in events] == [
        "loading",
        "encoding_image",
        "denoising",
        "decoding",
        "exporting",
    ]
    metadata = result.metadata
    assert metadata["image"] == str(image_path.resolve())
    assert metadata["width"] == 64
    assert metadata["height"] == 64
    assert metadata["source_width"] == 64
    assert metadata["source_height"] == 64
    assert metadata["image_encode_seconds"] is not None
    assert metadata["memory"]["mlx_peak_image_encode_bytes"] == 100
    assert output.read_bytes() == b"exported"


def test_video_generator_forwards_image_for_wan22(tmp_path):
    from mlx_one.video import VideoResult

    class StubPipeline:
        def __init__(self):
            self.requests = []

        def generate(self, request, *, cancel=None, progress=None):
            self.requests.append(request)
            return VideoResult(Path(request.output_path), {"ok": True})

    profile = video_profile(WAN22)
    stub = StubPipeline()
    generator = VideoGenerator(profile, None, stub)
    image_path = tmp_path / "input.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(image_path)
    output = tmp_path / "clip.mp4"
    generator.generate(
        "a cat",
        output=output,
        width=64,
        height=64,
        frames=5,
        fps=24,
        steps=50,
        seed=42,
        image=image_path,
    )
    assert stub.requests[0].image == str(image_path.resolve())


@pytest.mark.parametrize("model", [WAN21, FASTMETAL])
def test_t2v_only_models_reject_image(tmp_path, model):
    image_path = tmp_path / "input.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(image_path)
    with pytest.raises(ValueError, match="does not support image conditioning"):
        VideoRequest.create(
            video_profile(model),
            "a cat",
            width=64,
            height=64,
            frames=5,
            fps=16,
            steps=3,
            seed=42,
            image=image_path,
            output_path=tmp_path / "clip.mp4",
        )
