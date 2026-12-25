"""Backend-free Wan 2.1 video SDK and CLI contracts."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner

from mlx_one import VideoGenerator
from mlx_one.cli import main
from mlx_one.video import VideoRequest, VideoResult
from mlx_one.video.profiles import video_profile

WAN21 = "Wan-AI/Wan2.1-T2V-1.3B"
FASTMETAL = "FastVideo/FastMetal-1.3B-QAD"


class _StubPipeline:
    def __init__(self):
        self.requests = []
        self.cancel = None
        self.progress = None

    def generate(self, request, *, cancel=None, progress=None):
        self.requests.append(request)
        self.cancel = cancel
        self.progress = progress
        return VideoResult(
            Path(request.output_path),
            {"model": "stub", "output_path": str(request.output_path)},
        )


def test_video_generator_forwards_request_and_output_path(tmp_path):
    profile = video_profile(WAN21)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)
    output = tmp_path / "clip.mp4"

    result = generator.generate(
        "a cat",
        output=output,
        width=64,
        height=64,
        frames=5,
        fps=12,
        steps=2,
        seed=7,
    )

    assert len(stub.requests) == 1
    request = stub.requests[0]
    assert request.prompt == "a cat"
    assert (request.width, request.height, request.frames) == (64, 64, 5)
    assert (request.fps, request.steps, request.seed) == (12, 2, 7)
    assert request.output_path == output
    assert result.output_path == output
    assert result.metadata["output_path"] == str(output)


@pytest.mark.parametrize("frames", [3, 10, 125])
def test_video_generator_rejects_invalid_frames_before_pipeline(tmp_path, frames):
    profile = video_profile(WAN21)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)

    with pytest.raises(ValueError, match="frames"):
        generator.generate("a cat", output=tmp_path / "clip.mp4", frames=frames)
    assert stub.requests == []


def test_video_generator_from_pretrained_rejects_unwired_family(monkeypatch):
    called = []
    monkeypatch.setattr(
        "mlx_one.video.engine.resolve_checkpoint",
        lambda *args, **kwargs: called.append((args, kwargs)),
    )
    with pytest.raises(ValueError, match="not wired"):
        VideoGenerator.from_pretrained("FastVideo/FastMetal-5B-QAD")
    assert called == []


def test_video_generator_from_pretrained_builds_wan21_pipeline(tmp_path, monkeypatch):
    profile = video_profile(WAN21)
    fake_checkpoint = SimpleNamespace(root=tmp_path, profile=profile)
    calls = {}

    def fake_resolve(profile_arg, checkpoint, *, offline=False, verify_digests=False):
        calls["resolve"] = (profile_arg, checkpoint, offline, verify_digests)
        return fake_checkpoint

    monkeypatch.setattr("mlx_one.video.engine.resolve_checkpoint", fake_resolve)

    import mlx_one.models.video_generation.wan21.config as config_module
    import mlx_one.models.video_generation.wan21.pipeline as pipeline_module

    class FakeConfig:
        @classmethod
        def from_checkpoint(cls, root):
            calls["config_root"] = root
            return "config"

    class FakePipeline:
        def __init__(self, checkpoint, config, *, dtype=None, compile=False):
            calls["pipeline"] = (checkpoint, config, dtype, compile)

    monkeypatch.setattr(config_module, "Wan21Config", FakeConfig)
    monkeypatch.setattr(pipeline_module, "Wan21Pipeline", FakePipeline)

    generator = VideoGenerator.from_pretrained(
        WAN21,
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


def test_video_generator_from_pretrained_builds_fastmetal_pipeline(tmp_path, monkeypatch):
    profile = video_profile(FASTMETAL)
    fake_checkpoint = SimpleNamespace(root=tmp_path, profile=profile)
    calls = {}

    def fake_resolve(profile_arg, checkpoint, *, offline=False, verify_digests=False):
        calls["resolve"] = (profile_arg, checkpoint, offline, verify_digests)
        return fake_checkpoint

    monkeypatch.setattr("mlx_one.video.engine.resolve_checkpoint", fake_resolve)

    import mlx_one.models.video_generation.fastmetal.config as config_module
    import mlx_one.models.video_generation.fastmetal.pipeline as pipeline_module

    class FakeConfig:
        @classmethod
        def from_manifest(cls, root):
            calls["config_root"] = root
            return "config"

    class FakePipeline:
        def __init__(self, checkpoint, config, *, dtype=None, compile=False, offline=False):
            calls["pipeline"] = (checkpoint, config, dtype, compile, offline)

    monkeypatch.setattr(config_module, "FastMetalConfig", FakeConfig)
    monkeypatch.setattr(pipeline_module, "FastMetalPipeline", FakePipeline)

    generator = VideoGenerator.from_pretrained(
        FASTMETAL,
        checkpoint=tmp_path,
        offline=True,
        dtype="fp16",
        compile=True,
        verify_digests=True,
    )

    assert generator.profile == profile
    assert generator.checkpoint is fake_checkpoint
    assert isinstance(generator.pipeline, FakePipeline)
    assert calls["resolve"] == (profile, tmp_path, True, True)
    assert calls["config_root"] == tmp_path
    assert calls["pipeline"] == (fake_checkpoint, "config", "fp16", True, True)


def test_video_generator_fastmetal_profile_defaults(tmp_path):
    profile = video_profile(FASTMETAL)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)
    output = tmp_path / "clip.mp4"

    generator.generate("a cat", output=output)

    request = stub.requests[0]
    assert (request.width, request.height, request.frames) == (832, 480, 81)
    assert (request.fps, request.steps) == (16, 3)
    assert (request.guidance, request.shift) == (1.0, 8.0)
    assert request.output_path == output


def test_video_generator_fastmetal_rejects_more_than_three_steps(tmp_path):
    profile = video_profile(FASTMETAL)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)

    with pytest.raises(ValueError, match="at most 3 DMD steps"):
        generator.generate("a cat", output=tmp_path / "clip.mp4", steps=4)
    assert stub.requests == []


def test_video_cli_generate_forwards_request_and_output(tmp_path, monkeypatch):
    profile = video_profile(WAN21)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)
    calls = {}

    def fake_from_pretrained(model, *, checkpoint=None, offline=False, **kwargs):
        calls["from_pretrained"] = (model, checkpoint, offline)
        return generator

    monkeypatch.setattr(VideoGenerator, "from_pretrained", fake_from_pretrained)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "clip.mp4"

    result = CliRunner().invoke(
        main,
        [
            "video",
            "generate",
            "--model",
            WAN21,
            "--checkpoint",
            str(checkpoint),
            "--prompt",
            "a cat",
            "--output",
            str(output),
            "--width",
            "64",
            "--height",
            "64",
            "--frames",
            "5",
            "--steps",
            "2",
            "--fps",
            "12",
            "--seed",
            "7",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls["from_pretrained"] == (WAN21, str(checkpoint), False)
    assert len(stub.requests) == 1
    request = stub.requests[0]
    assert request.prompt == "a cat"
    assert request.output_path == output
    assert (request.width, request.height, request.frames) == (64, 64, 5)
    assert (request.steps, request.fps, request.seed) == (2, 12, 7)
    assert json.loads(result.output)["output_path"] == str(output)


def test_video_cli_rejects_invalid_frames_before_pipeline(tmp_path, monkeypatch):
    profile = video_profile(WAN21)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)
    monkeypatch.setattr(
        VideoGenerator, "from_pretrained", lambda model, **kwargs: generator
    )

    result = CliRunner().invoke(
        main,
        [
            "video",
            "generate",
            "--model",
            WAN21,
            "--prompt",
            "a cat",
            "--output",
            str(tmp_path / "clip.mp4"),
            "--frames",
            "10",
        ],
    )

    assert result.exit_code != 0
    assert "frames" in result.output
    assert stub.requests == []


def test_video_cli_fastmetal_generate_forwards_defaults(tmp_path, monkeypatch):
    profile = video_profile(FASTMETAL)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)
    calls = {}

    def fake_from_pretrained(model, *, checkpoint=None, offline=False, **kwargs):
        calls["from_pretrained"] = (model, checkpoint, offline)
        return generator

    monkeypatch.setattr(VideoGenerator, "from_pretrained", fake_from_pretrained)
    output = tmp_path / "clip.mp4"

    result = CliRunner().invoke(
        main,
        [
            "video",
            "generate",
            "--model",
            FASTMETAL,
            "--prompt",
            "a cat",
            "--output",
            str(output),
            "--offline",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls["from_pretrained"] == (FASTMETAL, None, True)
    request = stub.requests[0]
    assert (request.width, request.height, request.frames) == (832, 480, 81)
    assert (request.fps, request.steps) == (16, 3)
    assert request.output_path == output


def test_video_cli_fastmetal_rejects_more_than_three_steps(tmp_path, monkeypatch):
    profile = video_profile(FASTMETAL)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)
    monkeypatch.setattr(
        VideoGenerator, "from_pretrained", lambda model, **kwargs: generator
    )

    result = CliRunner().invoke(
        main,
        [
            "video",
            "generate",
            "--model",
            FASTMETAL,
            "--prompt",
            "a cat",
            "--output",
            str(tmp_path / "clip.mp4"),
            "--steps",
            "4",
        ],
    )

    assert result.exit_code != 0
    assert "at most 3 DMD steps" in result.output
    assert stub.requests == []


def test_taehv_offline_uses_verified_cached_weights(tmp_path, monkeypatch):
    import hashlib

    from mlx_one.models.video_generation.fastmetal import taehv

    cached = tmp_path / "taew2_1.pth"
    cached.write_bytes(b"synthetic taehv weights")
    digest = hashlib.sha256(cached.read_bytes()).hexdigest()
    monkeypatch.setattr(taehv, "TAEW2_1_SHA256", digest)

    def fail_network(*args, **kwargs):
        raise AssertionError("network access is blocked")

    monkeypatch.setattr(taehv.urllib.request, "urlretrieve", fail_network)
    path = taehv.ensure_taehv_checkpoint(z_dim=16, cache_dir=tmp_path, offline=True)
    assert path == cached


def test_taehv_offline_rejects_corrupt_cached_weights(tmp_path, monkeypatch):
    from mlx_one.models.video_generation.fastmetal import taehv

    cached = tmp_path / "taew2_1.pth"
    cached.write_bytes(b"corrupt taehv weights")
    monkeypatch.setattr(taehv, "TAEW2_1_SHA256", "0" * 64)

    def fail_network(*args, **kwargs):
        raise AssertionError("network access is blocked")

    monkeypatch.setattr(taehv.urllib.request, "urlretrieve", fail_network)
    with pytest.raises(RuntimeError, match="sha256"):
        taehv.ensure_taehv_checkpoint(z_dim=16, cache_dir=tmp_path, offline=True)


def test_taehv_offline_cache_miss_raises_without_network(tmp_path, monkeypatch):
    from mlx_one.models.video_generation.fastmetal import taehv

    def fail_network(*args, **kwargs):
        raise AssertionError("network access is blocked")

    monkeypatch.setattr(taehv.urllib.request, "urlretrieve", fail_network)
    with pytest.raises(FileNotFoundError, match="offline"):
        taehv.ensure_taehv_checkpoint(z_dim=16, cache_dir=tmp_path, offline=True)


def test_decode_latents_taehv_passes_offline_to_resolution(tmp_path, monkeypatch):
    import mlx.core as mx

    from mlx_one.models.video_generation.fastmetal import taehv

    calls = {}

    def fake_ensure(**kwargs):
        calls.update(kwargs)
        return tmp_path / "taew2_1.pth"

    class FakeDecoder:
        def __init__(self, path, *, z_dim):
            calls["decoder"] = (path, z_dim)

        def decode_ntchw(self, x):
            return x

    monkeypatch.setattr(taehv, "ensure_taehv_checkpoint", fake_ensure)
    monkeypatch.setattr(taehv, "MLXTAEHVDecoder", FakeDecoder)
    latents = mx.zeros((1, 2, 2, 16))
    out = taehv.decode_latents_taehv(latents, cache_dir=tmp_path, offline=True)
    assert tuple(out.shape) == (1, 2, 2, 16)
    assert calls["z_dim"] == 16
    assert calls["cache_dir"] == tmp_path
    assert calls["offline"] is True
    assert calls["checkpoint_path"] is None
    assert calls["decoder"] == (tmp_path / "taew2_1.pth", 16)


def test_fastmetal_pipeline_decode_passes_offline_to_taehv(tmp_path, monkeypatch):
    from mlx_one.models.video_generation.fastmetal import pipeline as pipeline_module
    from mlx_one.models.video_generation.fastmetal.config import FastMetalConfig

    profile = video_profile(FASTMETAL)
    checkpoint = SimpleNamespace(root=tmp_path, profile=profile)
    pipeline = pipeline_module.FastMetalPipeline(
        checkpoint,
        FastMetalConfig(),
        offline=True,
        taehv_cache_dir=tmp_path,
    )
    calls = {}

    def fake_decode(latents, **kwargs):
        calls["latents"] = latents
        calls["kwargs"] = kwargs
        return "decoded"

    monkeypatch.setattr(pipeline_module, "decode_latents_taehv", fake_decode)
    assert pipeline.decode("latents") == "decoded"
    assert calls["latents"] == "latents"
    assert calls["kwargs"] == {
        "z_dim": 16,
        "checkpoint_path": None,
        "cache_dir": tmp_path,
        "offline": True,
    }


def _pipeline_fixture(kind, *, offline=False):
    if kind == "wan21":
        from mlx_one.models.video_generation.wan21 import pipeline as pipeline_module
        from mlx_one.models.video_generation.wan21.config import Wan21Config

        profile = video_profile(WAN21)
        checkpoint = SimpleNamespace(root=Path("/tmp"), profile=profile)
        pipeline = pipeline_module.Wan21Pipeline(checkpoint, Wan21Config())
    else:
        from mlx_one.models.video_generation.fastmetal import pipeline as pipeline_module
        from mlx_one.models.video_generation.fastmetal.config import FastMetalConfig

        profile = video_profile(FASTMETAL)
        checkpoint = SimpleNamespace(root=Path("/tmp"), profile=profile)
        pipeline = pipeline_module.FastMetalPipeline(
            checkpoint, FastMetalConfig(), offline=offline
        )
    return pipeline, pipeline_module, profile


def _pipeline_request(profile, output):
    return VideoRequest.create(
        profile,
        "a cat",
        width=64,
        height=64,
        frames=5,
        fps=16,
        steps=3,
        seed=42,
        output_path=output,
    )


def _install_pipeline_stubs(
    monkeypatch,
    pipeline,
    pipeline_module,
    *,
    cancel_event=None,
    cancel_after_export=False,
):
    calls = {"encode": 0, "denoise": 0, "decode": 0, "export": 0}

    def encode_texts(*args, **kwargs):
        calls["encode"] += 1
        return None, None

    def denoise(
        initial_latents,
        context,
        context_null,
        *,
        steps,
        guidance,
        shift,
        cancel=None,
        progress=None,
        **kwargs,
    ):
        calls["denoise"] += 1
        if progress is not None:
            progress({"stage": "denoising", "step": 1, "total": steps})
        return initial_latents

    def decode(latents):
        calls["decode"] += 1
        import mlx.core as mx

        return mx.zeros((5, 8, 8, 3), dtype=mx.float32)

    def fake_export(frames, output_path, *, fps, **kwargs):
        calls["export"] += 1
        count = len(frames)
        calls["export_frames"] = count
        path = Path(output_path)
        path.write_bytes(b"exported")
        if cancel_after_export and cancel_event is not None:
            cancel_event.set()
        return {
            "path": str(path),
            "width": 8,
            "height": 8,
            "frames": count,
            "fps": fps,
            "duration_seconds": count / fps,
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
    return calls


@pytest.mark.parametrize("kind", ["wan21", "fastmetal"])
def test_pipeline_cancels_from_denoising_progress_callback(tmp_path, monkeypatch, kind):
    pipeline, pipeline_module, profile = _pipeline_fixture(kind)
    output = tmp_path / "clip.mp4"
    output.write_bytes(b"existing")
    cancel = threading.Event()
    calls = _install_pipeline_stubs(
        monkeypatch, pipeline, pipeline_module, cancel_event=cancel
    )

    def progress(event):
        if event.get("stage") == "denoising" and event.get("step") == 1:
            cancel.set()

    request = _pipeline_request(profile, output)
    with pytest.raises(CancelledError):
        pipeline.generate(request, cancel=cancel, progress=progress)
    assert calls["decode"] == 0
    assert calls["export"] == 0
    assert output.read_bytes() == b"existing"
    assert list(tmp_path.glob(".*.tmp.mp4")) == []


@pytest.mark.parametrize("kind", ["wan21", "fastmetal"])
def test_pipeline_cancels_from_exporting_callback(tmp_path, monkeypatch, kind):
    pipeline, pipeline_module, profile = _pipeline_fixture(kind)
    output = tmp_path / "clip.mp4"
    output.write_bytes(b"existing")
    cancel = threading.Event()
    calls = _install_pipeline_stubs(
        monkeypatch, pipeline, pipeline_module, cancel_event=cancel
    )

    def progress(event):
        if event.get("stage") == "exporting":
            cancel.set()

    request = _pipeline_request(profile, output)
    with pytest.raises(CancelledError):
        pipeline.generate(request, cancel=cancel, progress=progress)
    assert calls["decode"] == 1
    assert calls["export"] == 0
    assert output.read_bytes() == b"existing"
    assert list(tmp_path.glob(".*.tmp.mp4")) == []


@pytest.mark.parametrize("kind", ["wan21", "fastmetal"])
def test_pipeline_treats_post_export_cancellation_as_complete(
    tmp_path, monkeypatch, kind
):
    pipeline, pipeline_module, profile = _pipeline_fixture(kind)
    output = tmp_path / "clip.mp4"
    cancel = threading.Event()
    calls = _install_pipeline_stubs(
        monkeypatch,
        pipeline,
        pipeline_module,
        cancel_event=cancel,
        cancel_after_export=True,
    )
    request = _pipeline_request(profile, output)
    result = pipeline.generate(request, cancel=cancel)
    assert calls["export"] == 1
    assert result.output_path == output
    assert output.read_bytes() == b"exported"


@pytest.mark.parametrize("kind", ["wan21", "fastmetal"])
def test_pipeline_reports_per_phase_peak_memory(tmp_path, monkeypatch, kind):
    pipeline, pipeline_module, profile = _pipeline_fixture(kind)
    output = tmp_path / "clip.mp4"
    _install_pipeline_stubs(monkeypatch, pipeline, pipeline_module)
    peaks = iter([100, 200, 300, 400])
    reset_calls = []
    monkeypatch.setattr(
        pipeline_module, "phase_peak_bytes", lambda baseline: next(peaks)
    )
    monkeypatch.setattr(
        pipeline_module, "reset_peak_memory", lambda: reset_calls.append(1)
    )
    request = _pipeline_request(profile, output)
    result = pipeline.generate(request)
    memory = result.metadata["memory"]
    assert memory["mlx_peak_text_encode_bytes"] == 100
    assert memory["mlx_peak_denoise_bytes"] == 200
    assert memory["mlx_peak_decode_bytes"] == 300
    assert memory["mlx_peak_export_bytes"] == 400
    assert memory["mlx_peak_bytes"] == 400
    assert memory["mlx_active_bytes"] == 10
    assert memory["mlx_cached_bytes"] == 0
    assert memory["host_rss_peak_bytes"] == 1000
    assert memory["host_rss_current_bytes"] == 500
    assert memory["host_rss_peak_source"].startswith("resource.getrusage")
    assert memory["host_rss_current_source"] == "stub"
    assert len(reset_calls) >= 5
    if kind == "fastmetal":
        assert result.metadata["fast"] is False
        assert result.metadata["fast_factor"] is None
        assert result.metadata["denoised_frames"] == 5
        assert result.metadata["interpolated_frames_added"] == 0
        assert result.metadata["interpolated_frames_generated"] == 5
        assert result.metadata["interpolation_seconds"] is None
        assert result.metadata["interpolator"] is None
        assert memory["mlx_peak_interpolate_bytes"] is None


@pytest.mark.parametrize(
    ("target", "factor", "expected"),
    [(5, 2, 5), (9, 2, 5), (13, 2, 9), (81, 2, 41), (121, 2, 61)],
)
def test_rife_aligned_keyframe_count(target, factor, expected):
    from mlx_one.models.video_generation.fastmetal.rife import aligned_keyframe_count

    result = aligned_keyframe_count(target, factor, temporal_compression=4)
    assert result == expected
    assert (result - 1) % 4 == 0


def test_rife_interpolate_to_target_trims_and_preserves_order(monkeypatch):
    from mlx_one.models.video_generation.fastmetal.rife import interpolate as rife_interpolate

    def fake_pair(left, right, timestep, *, model=None, scale=1.0):
        return np.full_like(left, int(round(255 * timestep)))

    monkeypatch.setattr(rife_interpolate, "interpolate_pair", fake_pair)
    frames = [
        np.full((4, 4, 3), value, dtype=np.uint8) for value in (10, 20, 30, 40, 50)
    ]
    result = rife_interpolate.interpolate_to_target(
        frames, target_frames=7, factor=2, model=object()
    )
    assert len(result) == 7
    assert [int(frame[0, 0, 0]) for frame in result] == [
        10,
        128,
        20,
        128,
        30,
        128,
        40,
    ]


def test_rife_interpolate_frames_cancels_between_batches(monkeypatch):
    from mlx_one.models.video_generation.fastmetal.rife import interpolate as rife_interpolate

    monkeypatch.setattr(
        rife_interpolate,
        "interpolate_pair",
        lambda left, right, timestep, *, model=None, scale=1.0: left.copy(),
    )
    frames = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(5)]
    cancel = threading.Event()
    events = []

    def progress(event):
        events.append(event)
        cancel.set()

    with pytest.raises(CancelledError):
        rife_interpolate.interpolate_frames(
            frames,
            factor=2,
            model=object(),
            cancel=cancel,
            progress=progress,
            batch_size=1,
        )
    assert events == [{"stage": "interpolating", "done": 1, "total": 4}]


def test_rife_offline_missing_and_corrupt_assets(tmp_path):
    from mlx_one.models.video_generation.fastmetal.rife import (
        RIFEWeightsUnavailableError,
        ensure_rife_weights,
    )

    with pytest.raises(RIFEWeightsUnavailableError, match="offline"):
        ensure_rife_weights(cache_dir=tmp_path, offline=True)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(RIFEWeightsUnavailableError, match="sha256"):
        ensure_rife_weights(cache_dir=tmp_path, offline=True)


def test_video_request_fast_validation(tmp_path):
    fastmetal = video_profile(FASTMETAL)
    request = VideoRequest.create(
        fastmetal,
        "a cat",
        frames=81,
        fast=True,
        output_path=tmp_path / "clip.mp4",
    )
    assert request.fast is True
    assert request.fast_factor == 2
    assert request.denoised_frames == 41

    small = VideoRequest.create(
        fastmetal,
        "a cat",
        frames=5,
        fast=True,
        output_path=tmp_path / "small.mp4",
    )
    assert small.denoised_frames == 5

    with pytest.raises(ValueError, match="does not support fast mode"):
        VideoRequest.create(
            video_profile(WAN21),
            "a cat",
            frames=5,
            fast=True,
            output_path=tmp_path / "wan.mp4",
        )
    with pytest.raises(ValueError, match="fast_factor"):
        VideoRequest.create(
            fastmetal,
            "a cat",
            frames=81,
            fast=True,
            fast_factor=1,
            output_path=tmp_path / "bad.mp4",
        )


def test_video_generator_fast_forwards_request(tmp_path):
    profile = video_profile(FASTMETAL)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)
    output = tmp_path / "clip.mp4"

    generator.generate("a cat", output=output, frames=81, fast=True)

    request = stub.requests[0]
    assert request.fast is True
    assert request.fast_factor == 2
    assert request.denoised_frames == 41


def test_video_cli_fast_forwards_request(tmp_path, monkeypatch):
    profile = video_profile(FASTMETAL)
    stub = _StubPipeline()
    generator = VideoGenerator(profile, None, stub)
    monkeypatch.setattr(
        VideoGenerator, "from_pretrained", lambda model, **kwargs: generator
    )
    output = tmp_path / "clip.mp4"

    result = CliRunner().invoke(
        main,
        [
            "video",
            "generate",
            "--model",
            FASTMETAL,
            "--prompt",
            "a cat",
            "--output",
            str(output),
            "--frames",
            "81",
            "--fast",
        ],
    )

    assert result.exit_code == 0, result.output
    request = stub.requests[0]
    assert request.fast is True
    assert request.fast_factor == 2
    assert request.denoised_frames == 41


def test_fastmetal_pipeline_fast_path_interpolates_and_reports(tmp_path, monkeypatch):
    pipeline, pipeline_module, profile = _pipeline_fixture("fastmetal", offline=True)
    output = tmp_path / "clip.mp4"
    calls = _install_pipeline_stubs(monkeypatch, pipeline, pipeline_module)
    monkeypatch.setattr(
        pipeline_module,
        "frames_to_uint8",
        lambda frames: np.asarray(frames, dtype=np.uint8),
    )
    import mlx_one.models.video_generation.fastmetal.rife as rife

    rife_calls = {}

    def fake_interpolate(frames, target_frames, *, factor, offline, cancel, progress):
        rife_calls["frames"] = len(frames)
        rife_calls["target_frames"] = target_frames
        rife_calls["factor"] = factor
        rife_calls["offline"] = offline
        if progress is not None:
            progress({"stage": "interpolating", "done": 1, "total": 4})
        return [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(target_frames)]

    monkeypatch.setattr(rife, "interpolate_to_target", fake_interpolate)
    events = []
    request = VideoRequest.create(
        profile,
        "a cat",
        width=64,
        height=64,
        frames=9,
        fps=16,
        steps=3,
        seed=42,
        fast=True,
        output_path=output,
    )
    result = pipeline.generate(request, progress=events.append)
    assert rife_calls == {
        "frames": 5,
        "target_frames": 9,
        "factor": 2,
        "offline": True,
    }
    assert [event["stage"] for event in events] == [
        "loading",
        "denoising",
        "denoising",
        "decoding",
        "interpolating",
        "interpolating",
        "exporting",
    ]
    assert calls["export_frames"] == 9
    metadata = result.metadata
    assert metadata["fast"] is True
    assert metadata["fast_factor"] == 2
    assert metadata["denoised_frames"] == 5
    assert metadata["interpolated_frames_added"] == 4
    assert metadata["interpolated_frames_generated"] == 9
    assert metadata["exported_frames"] == 9
    assert metadata["output_fps"] == 16
    assert metadata["interpolation_seconds"] is not None
    assert metadata["interpolator"] == "rife-4.25"
    assert metadata["interpolator_revision"] == rife.RIFE_REVISION
    assert metadata["interpolator_model_sha256"] == rife.RIFE_MODEL_SHA256
    assert metadata["memory"]["mlx_peak_interpolate_bytes"] is not None


def test_fastmetal_pipeline_fast_path_cancels_during_interpolation(
    tmp_path, monkeypatch
):
    pipeline, pipeline_module, profile = _pipeline_fixture("fastmetal", offline=True)
    output = tmp_path / "clip.mp4"
    output.write_bytes(b"existing")
    calls = _install_pipeline_stubs(monkeypatch, pipeline, pipeline_module)
    monkeypatch.setattr(
        pipeline_module,
        "frames_to_uint8",
        lambda frames: np.asarray(frames, dtype=np.uint8),
    )
    import mlx_one.models.video_generation.fastmetal.rife as rife

    cancel = threading.Event()

    def fake_interpolate(frames, target_frames, *, factor, offline, cancel, progress):
        if progress is not None:
            progress({"stage": "interpolating", "done": 1, "total": 4})
        cancel.set()
        return [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(target_frames)]

    monkeypatch.setattr(rife, "interpolate_to_target", fake_interpolate)
    request = VideoRequest.create(
        profile,
        "a cat",
        width=64,
        height=64,
        frames=9,
        fps=16,
        steps=3,
        seed=42,
        fast=True,
        output_path=output,
    )
    with pytest.raises(CancelledError):
        pipeline.generate(request, cancel=cancel)
    assert calls["export"] == 0
    assert output.read_bytes() == b"existing"
    assert list(tmp_path.glob(".*.tmp.mp4")) == []


def test_video_cli_help_without_checkpoint(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("checkpoint resolution must not run for --help")

    monkeypatch.setattr("mlx_one.video.engine.resolve_checkpoint", fail)
    result = CliRunner().invoke(main, ["video", "generate", "--help"])
    assert result.exit_code == 0, result.output
    for option in (
        "--model",
        "--checkpoint",
        "--prompt",
        "--output",
        "--width",
        "--height",
        "--frames",
        "--steps",
        "--fps",
        "--seed",
    ):
        assert option in result.output


def test_video_import_without_metal():
    code = """
import importlib.abc, sys
class NoBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mlx', 'mlx_lm', 'torch', 'transformers'}:
            raise AssertionError('eager backend: ' + fullname)
sys.meta_path.insert(0, NoBackend())
import mlx_one
from mlx_one import VideoGenerator
from mlx_one.video import VideoGenerator as VideoGeneratorFromVideo
assert VideoGenerator is VideoGeneratorFromVideo
assert 'mlx.core' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
