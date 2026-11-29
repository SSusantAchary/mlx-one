"""Fake native engine used by the Playwright packaged-UI smoke test."""

from __future__ import annotations

import base64
import threading
import time
from concurrent.futures import CancelledError, Future
from dataclasses import replace

import uvicorn

from mlx_one.image import IMAGE_PROFILES, ImageResult
from mlx_one.server import ModelMetadata, RuntimeStats, create_app
from mlx_one.server.generation_engine import GenerationEvent


class FakeBundle:
    model_id = "test/native"


class FakeManager:
    def current_model(self) -> FakeBundle:
        return FakeBundle()

    def list_models(self) -> tuple[ModelMetadata, ...]:
        return (self.model_info(),)

    def model_info(self) -> ModelMetadata:
        return ModelMetadata("test/native", "qwen3", 4096, 1, {}, None)

    def unload(self) -> None:
        pass


class FakeEngine:
    stats = RuntimeStats()

    def stream(self, **kwargs: object):
        cancel = kwargs["cancel"]
        messages = kwargs["messages"]
        assert isinstance(cancel, threading.Event)
        assert isinstance(messages, list)
        if "reasoning-only" in messages[-1]["content"] and kwargs["options"].max_tokens <= 512:
            yield GenerationEvent(progress={
                "generated_tokens": 64, "phase": "reasoning", "reasoning_tokens": 60})
            time.sleep(1)
            yield GenerationEvent(finish_reason="length", metrics={"prompt_tokens": 20,
                "generated_tokens": 512, "reasoning_tokens": 508, "context_used": 532})
            return
        if "long" in messages[-1]["content"]:
            yield GenerationEvent(text="\n".join(f"Response line {line}" for line in range(100)))
        elif "slow" not in messages[-1]["content"]:
            yield GenerationEvent(text="Hello from native MLX")
        else:
            for _ in range(100):
                if cancel.is_set():
                    break
                yield GenerationEvent(text="tick ")
                time.sleep(0.03)
        yield GenerationEvent(
            finish_reason="stop",
            metrics={"prompt_tokens": 2, "generated_tokens": 1, "context_used": 3},
        )


class FakeTranscription:
    def capabilities(self):
        return {
            "enabled": True,
            "accepted_formats": ["audio/webm"],
            "max_bytes": 25 * 1024**2,
            "language_detection": True,
        }

    def __call__(self, audio, **kwargs):
        del kwargs
        assert audio
        return {"text": "editable local transcript", "language": "en"}


class FakeImageEngine:
    quantization = None
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRuoAAAAASUVORK5CYII="
    )

    def __init__(self, *, side=512, steps=4):
        self.profile = replace(IMAGE_PROFILES[0], max_side=side, default_steps=steps)

    def submit(self, prompt, *, width, height, seed=None, steps=None, cancel, progress):
        future = Future()
        progress({"stage": "queued"})

        def complete():
            if not future.set_running_or_notify_cancel():
                return
            progress({"stage": "denoising", "step": 1, "total": 2})
            if cancel.wait(5 if "slow" in prompt else 1.25):
                future.set_exception(CancelledError())
                return
            progress({"stage": "denoising", "step": 2, "total": 2})
            future.set_result(ImageResult(self.png, {
                "width": width, "height": height, "seed": seed if seed is not None else 1234,
                "timings_seconds": {"total": 1.25},
            }))

        threading.Thread(target=complete, daemon=True).start()
        return future

    def close(self):
        pass


if __name__ == "__main__":
    uvicorn.run(
        create_app(
            FakeManager(),
            FakeEngine(),
            task_services={"transcription": FakeTranscription()},
            image_engines={
                "test/image-a": FakeImageEngine(),
                "test/image-b": FakeImageEngine(side=256, steps=3),
            },
        ),
        host="127.0.0.1",
        port=8199,
    )
