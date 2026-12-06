import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from mlx_one.engine.memory import AdmissionStatus
from mlx_one.server.app import create_app
from mlx_one.server.generation_engine import GenerationEvent, RuntimeStats
from mlx_one.server.model_manager import ModelMetadata


class FakeBundle:
    model_id = "test/model"
    chat_template = SimpleNamespace(render=lambda messages: str(messages))
    tokenizer = SimpleNamespace(encode=lambda prompt: list(range(len(prompt.split()))))


class FakeManager:
    def current_model(self):
        return FakeBundle()

    def list_models(self):
        return (self.model_info(),)

    def model_info(self):
        return ModelMetadata("test/model", "qwen3", 4096, 10, {"bits": 4}, None)

    def unload(self):
        pass


class FakeEngineEngine:
    stats = RuntimeStats()

    def stream(self, **kwargs):
        cancel: threading.Event = kwargs["cancel"]
        if not cancel.is_set():
            yield GenerationEvent(text="Hello")
            yield GenerationEvent(
                finish_reason="stop",
                metrics={"prompt_tokens": 2, "generated_tokens": 1, "context_used": 3},
            )


class FailingEngine(FakeEngineEngine):
    def stream(self, **kwargs):
        del kwargs
        raise RuntimeError("generation failed")
        yield


def embedding_service(texts, **kwargs):
    assert kwargs["input_type"] == "document"
    return {
        "embeddings": [[float(index), 1.0] for index, _ in enumerate(texts)],
        "dimensions": 2,
        "input_type": kwargs["input_type"],
        "prompt_tokens": len(texts),
    }


def rerank_service(query, documents, **kwargs):
    assert query == "q"
    assert kwargs["top_k"] == 1
    return {
        "items": [
            {"index": 0, "document": documents[0], "score": 1.0, "probability": 0.9}
        ]
    }


def test_health_models_runtime_and_static_ui(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>mlx-one</h1>", encoding="utf-8")
    app = create_app(FakeManager(), FakeEngineEngine(), ui_dir=tmp_path)
    with TestClient(app) as client:
        assert client.get("/health").json()["runtime"] == "mlx"
        models = client.get("/v1/models").json()["data"]
        assert models[0]["id"] == "test/model"
        assert models[0]["mlx"]["quantization"] == {"bits": 4}
        assert client.get("/v1/runtime").json()["backend"] == "mlx"
        assert "mlx-one" in client.get("/").text
        assert "mlx-one" in client.get("/chat/anything").text


def test_compact_runtime_keeps_monitor_metrics_and_skips_diagnostics(tmp_path, monkeypatch):
    def unexpected_diagnostics():
        raise AssertionError("compact polling should skip detailed diagnostics")

    engine = FakeEngineEngine()
    engine.stats = RuntimeStats(decode_tokens_per_second=45.0, reused_prompt_tokens=700)
    engine.memory_pressure_stats = lambda: {"state": "normal"}
    engine.runtime_stats = unexpected_diagnostics
    monkeypatch.setattr("mlx_one.server.app.collect_doctor_report", unexpected_diagnostics)
    app = create_app(FakeManager(), engine, ui_dir=tmp_path)
    with TestClient(app) as client:
        response = client.get("/v1/runtime", params={"compact": "true"})
        assert response.status_code == 200
        payload = response.json()
        assert payload["model"]["id"] == "test/model"
        assert payload["scheduler"]["queue_depth"] == 0
        assert "forward_traces" not in payload["scheduler"]
        assert payload["decode_tokens_per_second"] == 45.0
        assert payload["reused_prompt_tokens"] == 700
        assert payload["inference"]["memory_pressure"]["state"] == "normal"
        assert 0 <= payload["hardware"]["disk_pct"] <= 100
        assert payload["recent_requests"] == []


def test_macos_monitor_uses_disk_counter_deltas_and_ignores_new_or_reset_devices(monkeypatch):
    from mlx_one.server import macos_metrics

    counters = iter((
        {"A": (10, 30), "B": (40, 60)},
        {"A": (210, 130), "B": (10, 20), "C": (900, 900)},
    ))
    timestamps = iter((2.0, 4.0))
    monkeypatch.setattr(macos_metrics, "time", SimpleNamespace(monotonic=lambda: next(timestamps)))
    monkeypatch.setattr(macos_metrics, "_disk_counters", lambda: next(counters))
    monkeypatch.setattr(macos_metrics, "_memory", lambda: (20, 32))
    monkeypatch.setattr(macos_metrics, "gpu_temperature", lambda: 67.5)
    monkeypatch.setattr(macos_metrics, "_query", lambda *_: '''
        "model" = "Apple M4"
        "gpu-core-count" = 10
        "PerformanceStatistics" = {"Device Utilization %"=78,"Alloc system memory"=9}
    ''')

    hardware = macos_metrics.MacHardware()
    first = hardware.sample()
    assert first["disk_read_bytes_per_second"] is None
    assert first["gpu_name"] == "Apple M4"
    assert first["gpu_load_pct"] == 78
    assert first["gpu_temp_c"] == 67.5
    assert first["gpu_unified_bytes"] == 9
    assert first["system_ram_used_bytes"] == 20
    second = hardware.sample()
    assert second["disk_read_bytes_per_second"] == 100
    assert second["disk_write_bytes_per_second"] == 50


def test_ioreport_energy_units_convert_to_watts():
    from mlx_one.server.ioreport import watts_from_energy

    assert watts_from_energy(1000, "mJ", 1.0) == 1.0
    assert watts_from_energy(1_000_000, "uJ", 1.0) == 1.0
    assert watts_from_energy(1_000_000_000, "nJ", 1.0) == 1.0
    assert watts_from_energy(500, "mJ", 2.0) == 0.25
    assert watts_from_energy(1, "J", 1.0) is None
    assert watts_from_energy(1, "mJ", 0) is None


def test_macos_hardware_merges_ioreport_power_and_memory(monkeypatch):
    from mlx_one.server import macos_metrics

    class FakeIOReport:
        def sample(self):
            return {"power_w": 4.5, "pcie_gbps": 0.0, "memory_gbps": 12.5}

    monkeypatch.setattr(macos_metrics, "IOReportSampler", FakeIOReport)
    monkeypatch.setattr(macos_metrics, "_disk_counters", lambda: {})
    monkeypatch.setattr(macos_metrics, "_memory", lambda: (None, None))
    monkeypatch.setattr(macos_metrics, "gpu_temperature", lambda: None)
    monkeypatch.setattr(macos_metrics, "_query", lambda *_: "")

    hardware = macos_metrics.MacHardware().sample()
    assert hardware["power_w"] == 4.5
    assert hardware["memory_gbps"] == 12.5


def test_non_streaming_and_streaming_chat(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("ok", encoding="utf-8")
    app = create_app(FakeManager(), FakeEngineEngine(), ui_dir=tmp_path)
    payload = {"model": "test/model", "messages": [{"role": "user", "content": "Hi"}]}
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "Hello"
        streamed = client.post("/v1/chat/completions", json={**payload, "stream": True})
        assert streamed.status_code == 200
        assert '"content":"Hello"' in streamed.text
        assert "data: [DONE]" in streamed.text
        history = client.get("/v1/runtime?compact=true").json()["recent_requests"]
        assert len(history) == 2
        for row in history:
            assert row["status"] == "Done"
            assert row["prompt"] is None
            assert row["prompt_tokens"] == 2
            assert row["generated_tokens"] == 1
            assert row["duration_ms"] >= 0


def test_monitor_scopes_prompt_previews_to_api_key(tmp_path: Path) -> None:
    from mlx_one.server.config import ServerConfig

    config = ServerConfig(api_keys=("client-one", "client-two"))
    app = create_app(FakeManager(), FakeEngineEngine(), ui_dir=tmp_path, config=config)
    first = {"Authorization": "Bearer client-one"}
    second = {"Authorization": "Bearer client-two"}
    prompt = "Summarize the project"
    payload = {"model": "test/model", "messages": [{"role": "user", "content": prompt}]}
    with TestClient(app) as client:
        assert client.post("/v1/chat/completions", json=payload, headers=first).status_code == 200
        endpoint = "/v1/runtime?compact=true"
        assert client.get(endpoint, headers=second).json()["recent_requests"] == []
        assert client.get(endpoint).status_code == 401
        assert client.get(endpoint, headers=first).json()["recent_requests"][0]["prompt"] == prompt


def test_compact_runtime_reports_progress_before_chat_finishes(tmp_path, monkeypatch):
    from mlx_one.server.config import ServerConfig

    ready, finish = threading.Event(), threading.Event()

    class PausedEngine(FakeEngineEngine):
        def stream(self, **kwargs):
            yield GenerationEvent(text="Hello", progress={
                "generated_tokens": 12, "phase": "generating", "prompt_tokens": 32,
                "decode_tokens_per_second": 20.0, "context_used": 44,
                "reused_prompt_tokens": 10, "private": "omitted",
            })
            ready.set()
            if finish.wait(5):
                yield GenerationEvent(finish_reason="stop", metrics={"generated_tokens": 13})

    config = ServerConfig(api_keys=("key-one", "key-two"))
    monkeypatch.setattr(
        "mlx_one.server.monitoring.MacHardware.sample", lambda _: {"gpu_load_pct": 67}
    )
    app = create_app(FakeManager(), PausedEngine(), ui_dir=tmp_path, config=config)
    first = {"Authorization": "Bearer key-one"}
    second = {"Authorization": "Bearer key-two"}
    request = {"model": "test/model", "max_tokens": 120,
               "messages": [{"role": "user", "content": "Hi"}]}
    endpoint = "/v1/runtime?compact=true"
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as worker:
        response = worker.submit(client.post, "/v1/chat/completions", json=request, headers=first)
        try:
            assert ready.wait(5)
            deadline = time.monotonic() + 2
            while True:
                snapshot = client.get(endpoint, headers=first).json()
                if snapshot["active_request"] is not None or time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
            assert snapshot["active_request"] == {
                "generated_tokens": 12, "phase": "generating", "prompt_tokens": 32,
                "decode_tokens_per_second": 20.0, "context_used": 44,
                "reused_prompt_tokens": 10, "max_tokens": 120,
            }
            assert snapshot["recent_requests"] == []
            assert client.get(endpoint, headers=second).json()["active_request"] is None
        finally:
            finish.set()
        assert response.result(timeout=5).status_code == 200
        snapshot = client.get(endpoint, headers=first).json()
        assert snapshot["active_request"] is None
        assert snapshot["recent_requests"][0]["generated_tokens"] == 13


def test_chat_validation_and_invalid_model(tmp_path: Path) -> None:
    app = create_app(FakeManager(), FakeEngineEngine(), ui_dir=tmp_path)
    with TestClient(app) as client:
        invalid = client.post(
            "/v1/chat/completions",
            json={"model": "other", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert invalid.status_code == 404
        malformed = client.post(
            "/v1/chat/completions",
            json={"model": "test/model", "messages": [{"role": "tool", "content": "x"}]},
        )
        assert malformed.status_code == 422
        oversized = client.post(
            "/v1/chat/completions",
            content=b"x" * (1024 * 1024 + 1),
            headers={"content-type": "application/json"},
        )
        assert oversized.status_code == 413


def test_runtime_errors_use_openai_error_shape(tmp_path: Path) -> None:
    app = create_app(FakeManager(), FailingEngine(), ui_dir=tmp_path)
    payload = {"model": "test/model", "messages": [{"role": "user", "content": "Hi"}]}
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 500
        assert response.json()["error"]["type"] == "server_error"
        streamed = client.post("/v1/chat/completions", json={**payload, "stream": True})
        assert streamed.status_code == 200
        assert '"type":"server_error"' in streamed.text
        assert "data: [DONE]" in streamed.text


def test_additive_embedding_and_rerank_endpoints(tmp_path: Path) -> None:
    app = create_app(
        FakeManager(),
        FakeEngineEngine(),
        ui_dir=tmp_path,
        task_services={"embedding": embedding_service, "rerank": rerank_service},
    )
    with TestClient(app) as client:
        embedded = client.post(
            "/v1/embeddings",
            json={"model": "test/model", "input": ["one", "two"]},
        )
        assert embedded.status_code == 200
        assert embedded.json()["data"][1]["embedding"] == [1.0, 1.0]
        assert embedded.json()["mlx"]["dimensions"] == 2

        reranked = client.post(
            "/v1/rerank",
            json={
                "model": "test/model",
                "query": "q",
                "documents": ["document"],
                "top_n": 1,
            },
        )
        assert reranked.status_code == 200
        assert reranked.json()["results"][0]["document"] == "document"


def test_private_transcription_capability_and_endpoint(tmp_path: Path) -> None:
    class TranscriptionService:
        def capabilities(self):
            return {
                "enabled": True,
                "accepted_formats": ["audio/webm"],
                "max_bytes": 25 * 1024**2,
                "language_detection": True,
            }

        def __call__(self, audio, *, media_type, language, task, cancel):
            assert audio == b"browser audio"
            assert media_type == "audio/webm"
            assert language == "en"
            assert task == "transcribe"
            assert not cancel.is_set()
            return {"text": "hello from the microphone", "language": "en"}

    app = create_app(
        FakeManager(),
        FakeEngineEngine(),
        ui_dir=tmp_path,
        task_services={"transcription": TranscriptionService()},
    )
    with TestClient(app) as client:
        runtime = client.get("/v1/runtime").json()
        assert runtime["transcription"]["enabled"] is True
        response = client.post(
            "/v1/audio/transcriptions",
            data={"model": "test/model", "language": "en"},
            files={"file": ("recording.webm", b"browser audio", "audio/webm")},
        )
        assert response.status_code == 200, response.text
        assert response.json()["text"] == "hello from the microphone"


def test_transcription_rejects_invalid_model_and_missing_capability(tmp_path: Path) -> None:
    app = create_app(FakeManager(), FakeEngineEngine(), ui_dir=tmp_path)
    with TestClient(app) as client:
        assert client.get("/v1/runtime").json()["transcription"]["enabled"] is False
        response = client.post(
            "/v1/audio/transcriptions",
            data={"model": "test/model"},
            files={"file": ("recording.webm", b"audio", "audio/webm")},
        )
        assert response.status_code == 400
        assert response.json()["error"]["type"] == "capability_error"


def test_multimodal_chat_requires_vision_service(tmp_path: Path) -> None:
    payload = {
        "model": "test/model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AA=="},
                    },
                ],
            }
        ],
    }
    app = create_app(FakeManager(), FakeEngineEngine(), ui_dir=tmp_path)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 400
        assert response.json()["error"]["type"] == "capability_error"


def test_memory_admission_rejects_before_generation(tmp_path: Path) -> None:
    class Admission:
        def stats(self):
            return {"process_bytes": 1}

        def decide(self, bundle, tokens, **kwargs):
            del bundle, tokens, kwargs
            return SimpleNamespace(
                status=AdmissionStatus.REJECT,
                reason="request exceeds the configured unified-memory capacity",
            )

    app = create_app(
        FakeManager(),
        FakeEngineEngine(),
        ui_dir=tmp_path,
        memory_admission=Admission(),  # type: ignore[arg-type]
    )
    payload = {"model": "test/model", "messages": [{"role": "user", "content": "Hi"}]}
    with TestClient(app) as client:
        assert client.get("/v1/runtime").json()["memory_budget"]["process_bytes"] == 1
        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 503
        assert response.json()["error"]["type"] == "capacity_error"


def test_explicit_capability_failure_is_structured_for_both_response_modes(tmp_path):
    from mlx_one.engine.modes import ModelCapabilityUnsupported

    class UnsupportedEngine(FakeEngineEngine):
        def stream(self, **kwargs):
            raise ModelCapabilityUnsupported("unsupported explicit inference mode")

    with TestClient(create_app(FakeManager(), UnsupportedEngine(), ui_dir=tmp_path)) as client:
        for streaming in (False, True):
            response = client.post("/v1/chat/completions", json={
                "model": "test/model", "messages": [{"role": "user", "content": "hi"}],
                "stream": streaming,
            })
            assert response.status_code == 400
            assert response.json()["error"]["code"] == "MODEL_CAPABILITY_UNSUPPORTED"
            assert response.json()["error"]["type"] == "capability_error"


class ReuseEngine(FakeEngineEngine):
    def __init__(self, reused: int) -> None:
        self.reused = reused

    def stream(self, **kwargs):
        cancel: threading.Event = kwargs["cancel"]
        if not cancel.is_set():
            yield GenerationEvent(text="Hello")
            yield GenerationEvent(
                finish_reason="stop",
                metrics={
                    "prompt_tokens": 10,
                    "generated_tokens": 1,
                    "reused_prompt_tokens": self.reused,
                    "prompt_cache_hit": self.reused > 0,
                    "time_to_first_token_ms": 12.5,
                },
            )


def test_cached_tokens_in_json_and_sse(tmp_path: Path) -> None:
    import json

    payload = {"model": "test/model", "messages": [{"role": "user", "content": "Hi"}]}
    # Cold miss, second-turn hit, and cache-disabled all report the same count
    # in JSON and in the final SSE usage chunk.
    for reused in (0, 6, 0):
        app = create_app(FakeManager(), ReuseEngine(reused), ui_dir=tmp_path)
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json=payload)
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == reused
            assert body["mlx"]["reused_prompt_tokens"] == reused
            assert body["mlx"]["time_to_first_token_ms"] == 12.5

            streamed = client.post(
                "/v1/chat/completions",
                json={**payload, "stream": True,
                      "stream_options": {"include_usage": True}},
            )
            assert streamed.status_code == 200, streamed.text
            chunks = [
                json.loads(line[len("data: "):])
                for line in streamed.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            usage_chunks = [chunk for chunk in chunks if chunk.get("usage")]
            assert usage_chunks, streamed.text
            assert usage_chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == reused
            assert usage_chunks[-1]["usage"]["prompt_tokens"] == 10


def test_runtime_never_exposes_principal_secret_or_api_keys(tmp_path: Path) -> None:
    from mlx_one.server.config import ServerConfig

    config = ServerConfig(api_keys=("client-key",), principal_secret="super-secret")
    app = create_app(FakeManager(), FakeEngineEngine(), ui_dir=tmp_path, config=config)
    with TestClient(app) as client:
        response = client.get(
            "/v1/runtime", headers={"Authorization": "Bearer client-key"})
        assert response.status_code == 200, response.text
        server = response.json()["server"]
        assert "principal_secret" not in server
        assert "api_keys" not in server
        assert "super-secret" not in response.text
