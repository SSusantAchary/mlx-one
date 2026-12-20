"""FastAPI application and OpenAI-compatible native inference routes."""

from __future__ import annotations

import asyncio
import base64
import hmac
import inspect
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import aclosing, asynccontextmanager
from importlib.resources import files
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from mlx_one.diagnostics import collect_doctor_report
from mlx_one.engine.execution_context import QueueFullError as DeviceQueueFullError
from mlx_one.engine.memory import AdmissionStatus
from mlx_one.engine.modes import ACTOR_MODES, ModelCapabilityUnsupported
from mlx_one.engine.selection import load_evidence
from mlx_one.image import ImageEngine, ImageMemoryError
from mlx_one.server.admission import MemoryAdmission
from mlx_one.server.config import ServerConfig
from mlx_one.server.generation_engine import GenerationEngine, GenerationEvent
from mlx_one.server.images import (
    ImageGenerationRequest,
    ImageRequestAbandoned,
    stream_image,
    wait_for_image,
)
from mlx_one.server.media import ImageResolver, MediaError
from mlx_one.server.model_manager import ModelManager
from mlx_one.server.monitoring import ServerMonitor
from mlx_one.server.scheduler import GenerationScheduler, QueueFullError, RequestTimeoutError
from mlx_one.server.schemas import (
    ChatCompletionRequest,
    CompletionRequest,
    EmbeddingRequest,
    RerankRequest,
)
from mlx_one.server.transcription import MAX_AUDIO_BYTES
from mlx_one.text import TextGenerationOptions


class BodyLimitMiddleware:
    def __init__(self, app: Any, limit: int = 1024 * 1024) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        limit = (
            32 * 1024**2
            if path in {"/v1/chat/completions", "/v1/ocr",
                        "/v1/tasks/zero-shot-image-classification",
                        "/v1/tasks/voice-activity-detection"}
            else 26 * 1024**2
            if path.startswith("/v1/audio/")
            else self.limit
        )
        headers = dict(scope.get("headers", ()))
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            declared = 0
        if declared > limit:
            response = _error(413, "request body exceeds its route limit", "invalid_request_error")
            await response(scope, receive, send)
            return
        if path == "/v1/chat/completions":
            await self._chat_request(scope, receive, send, limit)
            return
        consumed = 0

        async def limited_receive() -> dict[str, Any]:
            nonlocal consumed
            message = await receive()
            consumed += len(message.get("body", b""))
            scope.setdefault("state", {})["body_bytes"] = consumed
            if consumed > limit:
                raise _BodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            response = _error(413, "request body exceeds its route limit", "invalid_request_error")
            await response(scope, receive, send)

    async def _chat_request(
        self,
        scope: dict[str, Any],
        receive: Any,
        send: Any,
        limit: int,
    ) -> None:
        content = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            content.extend(message.get("body", b""))
            if len(content) > limit:
                response = _error(
                    413,
                    "request body exceeds its route limit",
                    "invalid_request_error",
                )
                await response(scope, receive, send)
                return
            more_body = bool(message.get("more_body", False))
        scope.setdefault("state", {})["body_bytes"] = len(content)
        if len(content) > self.limit and not _is_multimodal_chat_body(content):
            response = _error(413, "text request body exceeds 1 MiB", "invalid_request_error")
            await response(scope, receive, send)
            return
        delivered = False

        async def replay() -> dict[str, Any]:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(content), "more_body": False}

        await self.app(scope, replay, send)


class _BodyTooLarge(Exception):
    pass


def _is_multimodal_chat_body(content: bytes) -> bool:
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return False
    messages = payload.get("messages", ()) if isinstance(payload, dict) else ()
    return any(
        isinstance(message, dict)
        and isinstance(message.get("content"), list)
        and any(
            isinstance(part, dict) and part.get("type") == "image_url"
            for part in message["content"]
        )
        for message in messages
    )


def _cache_bits(cache_type: str) -> int:
    return {"q4_0": 4, "q8_0": 8}.get(cache_type, 16)


def create_app(
    model_manager: ModelManager | None = None,
    generation_engine: GenerationEngine | None = None,
    scheduler: GenerationScheduler | None = None,
    ui_dir: str | Path | None = None,
    config: ServerConfig | None = None,
    task_services: Mapping[str, Any] | None = None,
    image_resolver: ImageResolver | None = None,
    memory_admission: MemoryAdmission | None = None,
    image_engines: Mapping[str, ImageEngine] | None = None,
) -> FastAPI:
    settings = config or ServerConfig(warmup=False, cache_prompt=False, timeout=0)
    monitor = ServerMonitor()
    image_models = dict(image_engines or {})
    manager = model_manager or ModelManager(
        alias=settings.alias, context_length=settings.context_length
    )
    try:
        primary = manager.current_model()
    except RuntimeError:
        primary = None
    if primary is not None and (hasattr(primary, "classification") or hasattr(primary, "ner")
                                or hasattr(primary, "zero_shot") or hasattr(primary, "vad")
                                or hasattr(primary, "native_task")):
        if (settings.inference_mode not in {None, "reference_dense"}
                or settings.execution_dtype not in {None, "float32"}):
            raise ValueError("classification tasks require native FP32 reference execution")
    engine = generation_engine or GenerationEngine(
        manager,
        prefix_cache_bytes=settings.prefix_cache_bytes,
        cache_backend=settings.cache_backend,
        inference_mode=settings.inference_mode,
        mlxboost_config=settings.mlxboost_config,
        execution_dtype=settings.execution_dtype,
        prefill_chunk_size=min(settings.prefill_chunk_size or 512, settings.max_prefill_tokens,
                               max((settings.max_batch_tokens or 2048) // 2, 1)),
        cache_block_size=settings.cache_block_size,
        cache_memory_budget_bytes=settings.cache_memory_budget_bytes,
        memory_pressure_config=settings.memory_pressure_config,
        cache_type_k=settings.cache_type_k, cache_type_v=settings.cache_type_v,
        ssd_cache_directory=settings.ssd_cache_directory,
        ssd_cache_budget_bytes=settings.ssd_cache_budget_bytes,
        ssd_staging_budget_bytes=settings.ssd_staging_budget_bytes,
        ssd_max_entries=settings.ssd_max_entries,
        qualification_registry=load_evidence(settings.qualification_evidence),
        qualification_profile=settings.qualification_profile or {
                               "context_tokens": settings.context_length,
                               "slots": settings.parallel,
                               "chunk_tokens": settings.prefill_chunk_size,
                               "ttft_budget_ms": settings.ttft_budget_ms,
                               "decode_gap_budget_ms": settings.decode_gap_budget_ms},
    )
    if settings.inference_mode in ACTOR_MODES:
        from mlx_one.engine.actor import InferenceActor
        from mlx_one.engine.batching import BatchingConfig
        from mlx_one.engine.dispatch import DispatchRunner

        if scheduler is not None and not isinstance(scheduler, InferenceActor):
            raise ValueError("experimental_dense_batch requires the inference actor")
        jobs = scheduler or InferenceActor(BatchingConfig(
            max_sequences=settings.parallel, queue_size=settings.queue_size,
            timeout=settings.timeout,
            prefill_chunk_size=settings.prefill_chunk_size or 512,
            max_scheduled_tokens=settings.max_batch_tokens or 2048,
            max_prefill_tokens=settings.max_prefill_tokens,
            admission_policy=settings.admission_policy), runner=DispatchRunner())
    else:
        jobs = scheduler or GenerationScheduler(max_pending=settings.queue_size,
                                                parallel=settings.parallel,
                                                timeout=settings.timeout)
    if settings.inference_mode in ACTOR_MODES:
        engine.bind_actor(jobs)
    bearer = HTTPBearer(auto_error=False)
    services = dict(task_services or {})
    owned_native_task_service = None
    if primary is not None and hasattr(primary, "native_task"):
        from mlx_one.engine.batching import BatchingConfig
        from mlx_one.engine.service import InferenceService

        owned_native_task_service = InferenceService(batching_config=BatchingConfig(
            max_sequences=8, max_scheduled_tokens=8192,
            task_transient_budget_bytes=(4 if primary.architecture == "kokoro" else 1)*1024**3,
            timeout=settings.timeout,
            queue_size=settings.queue_size))
        owned_native_task_service.register_task("primary", primary.native_task)
        services.setdefault(primary.task_name, owned_native_task_service)
    try:
        primary_retrieval = getattr(manager.current_model(), "retrieval", None)
        if primary_retrieval is not None:
            from mlx_one.server.retrieval import serving_operation

            task = primary_retrieval.task
            services.setdefault(
                "embedding" if task == "embedding" else "rerank",
                serving_operation(manager, task),
            )
    except RuntimeError:
        pass
    try:
        info = manager.model_info()
        if ("image" in getattr(info, "modalities", ()) and "ocr.recognize" not in info.tasks
                and "zero-shot-image-classification" not in info.tasks):
            services.setdefault("vision", engine)
    except RuntimeError:
        pass
    owned_vad_service = None
    try:
        primary_vad = getattr(manager.current_model(), "vad", None)
        if primary_vad is not None:
            from mlx_one.audio.vad import VADEngine

            owned_vad_service = VADEngine(primary_vad, timeout=settings.timeout,
                                         queue_size=settings.queue_size)
            services.setdefault("voice-activity-detection", owned_vad_service)
    except RuntimeError:
        pass
    owned_zero_shot_service = None
    try:
        primary_zero_shot = getattr(manager.current_model(), "zero_shot", None)
        if primary_zero_shot is not None:
            from mlx_one.classification import ZeroShotImageEngine

            owned_zero_shot_service = ZeroShotImageEngine(
                primary_zero_shot, timeout=settings.timeout, queue_size=settings.queue_size)
            services.setdefault("zero-shot-image-classification", owned_zero_shot_service)
    except RuntimeError:
        pass
    owned_ner_service = None
    try:
        primary_ner = getattr(manager.current_model(), "ner", None)
        if primary_ner is not None:
            from mlx_one.classification import TokenClassificationEngine

            owned_ner_service = TokenClassificationEngine(
                primary_ner, timeout=settings.timeout, queue_size=settings.queue_size)
            services.setdefault("token-classification", owned_ner_service)
    except RuntimeError:
        pass
    owned_classification_service = None
    try:
        primary_classification = getattr(manager.current_model(), "classification", None)
        if primary_classification is not None:
            from mlx_one.classification import ClassificationEngine

            owned_classification_service = ClassificationEngine(
                primary_classification, timeout=settings.timeout, queue_size=settings.queue_size)
            services.setdefault("text-classification", owned_classification_service)
    except RuntimeError:
        pass
    owned_audio_service = None
    owned_ocr_service = None
    try:
        primary_ocr = getattr(manager.current_model(), "ocr", None)
        if primary_ocr is not None:
            from mlx_one.ocr import OCREngine, OCRLimits

            owned_ocr_service = OCREngine(primary_ocr, limits=OCRLimits(
                timeout_seconds=settings.timeout or 300))
            services.setdefault("ocr", owned_ocr_service)
    except RuntimeError:
        pass
    try:
        primary_audio = getattr(manager.current_model(), "audio", None)
        if primary_audio is not None:
            from mlx_one.server.audio import NativeAudioService

            audio_service = NativeAudioService(primary_audio)
            owned_audio_service = audio_service
            family = manager.model_info().architecture
            if family == "qwen3_forced_aligner":
                services.setdefault("alignment", audio_service)
            else:
                services.setdefault("transcription", audio_service)
            if family == "lfm2_audio":
                services.setdefault("speech", audio_service)
    except RuntimeError:
        pass
    images = image_resolver or ImageResolver(allow_remote=False)
    bearer_dependency = Depends(bearer)

    principal_secret = (
        settings.principal_secret.encode()
        if settings.principal_secret is not None else uuid.uuid4().bytes
    )
    principal_prefix = (
        "principal-stable:" if settings.principal_secret is not None else "principal:"
    )

    async def authorize(
        request: Request,
        credentials: HTTPAuthorizationCredentials | None = bearer_dependency,
    ) -> None | JSONResponse:
        request.state.cache_namespace = f"anonymous:{uuid.uuid4().hex}"
        if not settings.api_keys:
            return None
        supplied = (
            credentials.credentials
            if credentials and credentials.scheme.lower() == "bearer"
            else ""
        )
        valid = False
        for key in settings.api_keys:
            valid |= hmac.compare_digest(supplied, key)
        if not valid:
            return _error(
                401,
                "invalid or missing API key",
                "authentication_error",
                headers={"WWW-Authenticate": "Bearer"},
            )
        request.state.cache_namespace = principal_prefix + hmac.new(
            principal_secret, supplied.encode(), "sha256").hexdigest()
        return None

    authorization_dependency = Depends(authorize)

    def monitor_principal(request: Request) -> str | None:
        return request.state.cache_namespace if settings.api_keys else None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        def release() -> None:
            close_engine = getattr(engine, "close", None)
            if callable(close_engine):
                close_engine()
            else:
                clear_caches = getattr(engine, "clear_caches", None)
                if callable(clear_caches):
                    clear_caches()
            if owned_vad_service is not None:
                owned_vad_service.close()
            if owned_zero_shot_service is not None:
                owned_zero_shot_service.close()
            if owned_ner_service is not None:
                owned_ner_service.close()
            if owned_classification_service is not None:
                owned_classification_service.close()
            if owned_native_task_service is not None:
                owned_native_task_service.close()
            if owned_audio_service is not None:
                owned_audio_service.close()
            if owned_ocr_service is not None:
                owned_ocr_service.close()
            for image_engine in image_models.values():
                image_engine.close()
            manager.unload()

        try:
            yield
        finally:
            jobs.close(finalizer=release)

    from mlx_one import __version__

    app = FastAPI(title="mlx-one", version=__version__, lifespan=lifespan)
    app.add_middleware(BodyLimitMiddleware, limit=1024 * 1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [".".join(str(part) for part in error["loc"])[:200] + ": "
                   + error["msg"][:200] for error in exc.errors()[:8]]
        return _error(422, "; ".join(details), "invalid_request_error")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "runtime": "mlx", "platform": "apple-silicon"}

    @app.get("/v1/models")
    async def models(auth: None | JSONResponse = authorization_dependency) -> Any:
        if auth is not None:
            return auth
        from mlx_one.core.release_support import checkpoint_release_status

        return {
            "object": "list",
            "data": [
                {
                    "id": item.id,
                    "object": "model",
                    "owned_by": "mlx-one",
                    "mlx": {
                        "architecture": item.architecture,
                        "parameters": item.parameter_count,
                        "quantization": item.quantization or None,
                        "context_length": item.context_length,
                        "revision": item.revision,
                        "tasks": list(item.tasks),
                        "modalities": list(item.modalities),
                        "release_support": checkpoint_release_status(
                            item.id, item.revision, architecture=item.architecture),
                    },
                }
                for item in manager.list_models()
            ] + [
                {"id": name, "object": "model", "owned_by": "mlx-one", "mlx": {
                    "architecture": item.profile.family,
                    "revision": item.profile.revision,
                    "tasks": [item.profile.task.value],
                    "modalities": ["image", "text"],
                    "quantization": item.profile.precision(item.quantization),
                }}
                for name, item in image_models.items()
                if name != item.profile.q4_model
                and item.quantization in item.profile.qualified_precisions
            ],
        }

    @app.post("/v1/images/generations")
    async def generate_image(
        payload: ImageGenerationRequest, request: Request,
        auth: None | JSONResponse = authorization_dependency,
    ) -> Any:
        if auth is not None:
            return auth
        image_engine = image_models.get(payload.model)
        if image_engine is None:
            return _error(404, "unknown image model", "invalid_request_error",
                          code="model_not_found")
        if payload.stream:
            return StreamingResponse(
                _image_sse(request, payload, image_engine, settings.timeout),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            result = await wait_for_image(request, payload, image_engine, settings.timeout)
        except ValueError as exc:
            return _error(400, str(exc), "invalid_request_error")
        except DeviceQueueFullError:
            return _error(429, "image generation queue is full", "rate_limit_error")
        except ImageMemoryError as exc:
            return JSONResponse(status_code=503, content={"error": {
                "message": str(exc), "type": "server_error", "code": "insufficient_memory",
            }})
        except ImageRequestAbandoned as exc:
            return _error(exc.status, exc.message, "invalid_request_error")
        except Exception:
            return _error(500, "", "server_error")
        return {
            "created": int(time.time()),
            "data": [{"b64_json": base64.b64encode(result.png).decode("ascii")}],
        }

    @app.post("/v1/images/edits", include_in_schema=False)
    async def edit_image(auth: None | JSONResponse = authorization_dependency) -> Any:
        if auth is not None:
            return auth
        return _error(400, "image editing is unavailable", "invalid_request_error",
                      code="unsupported_operation")

    @app.get("/v1/runtime")
    async def runtime(request: Request, compact: bool = False,
                      auth: None | JSONResponse = authorization_dependency) -> Any:
        if auth is not None:
            return auth
        result: dict[str, Any] = {"backend": "mlx", "device": "gpu"}
        if not compact:
            try:
                report = collect_doctor_report()
                result.update({"chip": report.chip, "platform": report.operating_system.lower()})
            except Exception:
                result.update({"chip": None, "platform": "apple-silicon"})
        try:
            result["model"] = manager.model_info().to_dict()
        except RuntimeError:
            result["model"] = None
        result.update(
            {key: value for key, value in engine.stats.to_dict().items() if value is not None}
        )
        result["server"] = settings.public_dict()
        scheduler_stats = jobs.stats()
        result["scheduler"] = ({key: value for key, value in scheduler_stats.items()
                                if key != "forward_traces"} if compact else scheduler_stats)
        cache_stats = getattr(engine, "cache_stats", None)
        result["cache"] = cache_stats() if callable(cache_stats) else {}
        if memory_admission is not None:
            result["memory_budget"] = memory_admission.stats()
        if compact:
            principal = monitor_principal(request)
            pressure = getattr(engine, "memory_pressure_stats", None)
            result["inference"] = {"memory_pressure": pressure() if callable(pressure) else None}
            result["hardware"] = await monitor.hardware()
            result["active_request"] = monitor.active(principal)
            result["recent_requests"] = monitor.recent(principal)
            return result
        runtime_stats = getattr(engine, "runtime_stats", None)
        if callable(runtime_stats):
            result["inference"] = runtime_stats()
        transcription = services.get("transcription")
        capability = getattr(transcription, "capabilities", None)
        result["transcription"] = (
            capability()
            if callable(capability)
            else {
                "enabled": transcription is not None,
                "accepted_formats": [],
                "max_bytes": MAX_AUDIO_BYTES,
                "language_detection": transcription is not None,
            }
        )
        if result["transcription"]["enabled"]:
            measured = getattr(manager, "transcription_bytes", 0)
            result["transcription"]["model_memory_bytes"] = measured or None
        # Configured image engines are discoverable here even when they are
        # intentionally omitted from the qualified /v1/models list.
        result["images"] = [
            {
                "id": name,
                "family": item.profile.family,
                "revision": item.profile.artifact_revision(getattr(item, "model", name)),
                "quantization": item.profile.precision(
                    item.quantization,
                    published=getattr(item, "model", name) == item.profile.q4_model,
                ),
                "default_steps": item.profile.default_steps,
                "max_steps": item.profile.max_steps,
                "max_side": item.profile.max_side,
                "size_multiple": item.profile.size_multiple,
                "max_pixels": item.profile.max_pixels,
                "max_prompt_chars": item.profile.max_prompt_chars,
            }
            for name, item in image_models.items()
        ]
        return result

    @app.post("/v1/completions")
    async def completions(
        request: Request,
        body: CompletionRequest,
        auth: None | JSONResponse = authorization_dependency,
    ) -> Any:
        if auth is not None:
            return auth
        invalid_model = _validate_task_model(manager, body.model)
        if invalid_model is not None:
            return invalid_model
        try:
            from mlx_one.core.registry import get_registration
            from mlx_one.engine.prompts import prepare_completion

            if not get_registration(manager.model_info().architecture).supports("text-generation"):
                return _error(400, "model does not support text generation", "capability_error")
            execute = getattr(engine, "stream_completion", None)
            if not callable(execute):
                return _error(400, "raw completions are unavailable", "capability_error")
            bundle = manager.current_model()
            context = manager.model_info().context_length
            prepared = prepare_completion(bundle, body.prompt, body.max_tokens, context)
            options = TextGenerationOptions(
                max_tokens=body.max_tokens, temperature=body.temperature,
                top_k=body.top_k, top_p=body.top_p, seed=body.seed,
                stop=(body.stop,) if isinstance(body.stop, str) else tuple(body.stop or ()),
            )
            admission_check = None
            if memory_admission is not None:
                def admission_check():
                    stats = engine.cache_stats() if callable(
                        getattr(engine, "cache_stats", None)) else {}
                    return memory_admission.decide(
                        bundle, len(prepared.token_ids) + body.max_tokens,
                        key_bits=_cache_bits(settings.cache_type_k),
                        value_bits=_cache_bits(settings.cache_type_v),
                        speculative=settings.spec_type == "draft-mtp",
                        prefix_cache_bytes=int(stats.get("prefix_bytes", 0)),
                    )

                decision = admission_check()
                if decision.status is AdmissionStatus.REJECT:
                    return _error(503, decision.reason or "request exceeds memory capacity",
                                  "capacity_error")
            stream = jobs.schedule(
                lambda cancel: execute(
                    model=body.model, prompt=body.prompt, options=options, cancel=cancel,
                    context_length=context, cache_prompt=settings.cache_prompt,
                    cache_reuse=settings.cache_reuse, cache_entries=settings.parallel,
                    cache_idle_slots=settings.cache_idle_slots,
                    cache_namespace=request.state.cache_namespace,
                    cache_type_k=settings.cache_type_k, cache_type_v=settings.cache_type_v,
                    spec_type=settings.spec_type, spec_draft_n_max=settings.spec_draft_n_max,
                ), admission=admission_check,
            )
        except QueueFullError:
            return _error(429, "generation queue is full", "rate_limit_error")
        except (RuntimeError, ValueError, KeyError) as exc:
            return _error(400, str(exc), "invalid_request_error")
        completion_id, created = f"cmpl-{uuid.uuid4().hex}", int(time.time())
        stream = _until_disconnected(
            request,
            monitor.observe(stream, monitor_principal(request), body.prompt, body.max_tokens),
        )
        if body.stream:
            try:
                first_event = await anext(stream)
            except ModelCapabilityUnsupported as exc:
                await stream.aclose()
                return _error(400, str(exc), "capability_error", code=exc.code)
            except RequestTimeoutError as exc:
                await stream.aclose()
                return _error(408, str(exc), "timeout_error")
            except (RuntimeError, ValueError) as exc:
                await stream.aclose()
                return _error(400, str(exc), "invalid_request_error")
            except StopAsyncIteration:
                await stream.aclose()
                return _error(500, "generation ended without a result", "server_error")
            return StreamingResponse(
                _sse(request, stream, completion_id, created, body.model,
                     first_event=first_event, text_completion=True),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        content, terminal = "", None
        try:
            async for event in stream:
                content += event.text
                if event.finish_reason is not None:
                    terminal = event
        except ModelCapabilityUnsupported as exc:
            return _error(400, str(exc), "capability_error", code=exc.code)
        except RequestTimeoutError as exc:
            return _error(408, str(exc), "timeout_error")
        except ValueError as exc:
            return _error(400, str(exc), "invalid_request_error")
        except Exception as exc:
            return _error(500, str(exc), "server_error")
        finally:
            await stream.aclose()
        if terminal is None:
            return _error(500, "generation ended without a terminal result", "server_error")
        metrics = terminal.metrics or {}
        prompt_tokens = int(metrics.get("prompt_tokens", 0))
        generated_tokens = int(metrics.get("generated_tokens", 0))
        cached_tokens = int(metrics.get("reused_prompt_tokens", 0) or 0)
        return {
            "id": completion_id, "object": "text_completion", "created": created,
            "model": body.model,
            "choices": [{"index": 0, "text": content, "logprobs": None,
                         "finish_reason": terminal.finish_reason}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": generated_tokens,
                      "total_tokens": prompt_tokens + generated_tokens,
                      "prompt_tokens_details": {"cached_tokens": cached_tokens}},
            "mlx": metrics,
        }

    @app.post("/v1/chat/completions")
    async def chat(
        request: Request,
        body: ChatCompletionRequest,
        auth: None | JSONResponse = authorization_dependency,
    ) -> Any:
        if auth is not None:
            return auth
        try:
            bundle = manager.current_model()
            exposed_model = manager.model_info().id
            if body.model != exposed_model:
                return _error(404, f"model {body.model!r} is not loaded", "invalid_request_error")
            if (hasattr(bundle, "classification") or hasattr(bundle, "ner")
                    or hasattr(bundle, "zero_shot") or hasattr(bundle, "vad")):
                return _error(
                    400, "use the matching /v1/tasks classification endpoint for this model",
                    "capability_error",
                )
            if hasattr(bundle, "audio"):
                return _error(400, "use the audio endpoints for this model", "capability_error")
            if hasattr(bundle, "ocr"):
                return _error(400, "use /v1/ocr for this OCR model", "capability_error")
            effective_reasoning = body.reasoning or settings.reasoning
            effective_reasoning_budget = (
                body.reasoning_budget
                if body.reasoning_budget is not None
                else settings.reasoning_budget
            )
            multimodal = any(isinstance(item.content, list)
                             and any(part.type == "image_url" for part in item.content)
                             for item in body.messages)
            if not multimodal and getattr(request.state, "body_bytes", 0) > 1024 * 1024:
                return _error(413, "text request body exceeds 1 MiB", "invalid_request_error")
            if multimodal and settings.inference_mode in ACTOR_MODES:
                raise ModelCapabilityUnsupported("dense batching supports Qwen text requests only")
            selected_engine = services.get("vision") if multimodal else engine
            if selected_engine is None:
                return _error(
                    400,
                    "the loaded model does not support vision chat requests",
                    "capability_error",
                )
            if not multimodal and effective_reasoning == "on" and (
                bundle.chat_template is None
                or "enable_thinking" not in (bundle.chat_template.template or "")
            ):
                return _error(
                    400,
                    "loaded chat template does not support explicit reasoning control",
                    "invalid_request_error",
                )
            has_tool_history = any(item.tool_calls or item.role == "tool" for item in body.messages)
            if body.tools or has_tool_history or body.tool_choice not in (None, "none"):
                if getattr(bundle, "architecture", None) != "gpt_oss" or multimodal:
                    return _error(400, "function calling is supported for GPT-OSS text only",
                                  "capability_error")
            if (body.tool_choice == "required"
                    or not isinstance(body.tool_choice, (str, type(None)))):
                return _error(400, "required and named tool choice are not supported",
                              "capability_error")
            if any(tool.function.strict for tool in body.tools or []):
                return _error(400, "strict schema-constrained generation is not supported",
                              "capability_error")
            if getattr(bundle, "architecture", None) == "gpt_oss" and (
                effective_reasoning != "auto" or effective_reasoning_budget != -1
            ):
                return _error(400, "GPT-OSS reasoning switches and token budgets are not supported",
                              "capability_error")
            tool_settings = {}
            if body.tools is not None or body.tool_choice is not None or has_tool_history:
                tool_settings = {"tools": [tool.model_dump(exclude_none=True)
                                           for tool in body.tools or []],
                                 "tool_choice": body.tool_choice,
                                 "parallel_tool_calls": body.parallel_tool_calls}
            if body.reasoning_effort is not None:
                if (getattr(bundle, "architecture", None) != "gpt_oss"
                        or body.reasoning_effort not in {"low", "medium", "high"}):
                    return _error(400, "GPT-OSS supports reasoning_effort low, medium, or high",
                                  "capability_error")
                tool_settings["reasoning_effort"] = body.reasoning_effort
            stop = (body.stop,) if isinstance(body.stop, str) else tuple(body.stop or ())
            options = TextGenerationOptions(
                max_tokens=body.max_tokens,
                temperature=body.temperature,
                top_k=body.top_k,
                top_p=body.top_p,
                seed=body.seed,
                stop=stop,
            )
            messages = [item.model_dump(exclude_none=True) for item in body.messages]
            if not multimodal:
                for message in messages:
                    if isinstance(message.get("content"), list):
                        message["content"] = "\n".join(part["text"] for part in message["content"])
            if multimodal:
                messages = await _resolve_message_images(messages, images)
            admission_check = None
            if tool_settings:
                from mlx_one.engine.prompts import prepare_chat
                prepare_chat(bundle, messages, body.max_tokens, manager.model_info().context_length,
                             context_shift=settings.context_shift, rendering_options=tool_settings)
            if memory_admission is not None and not multimodal:
                prompt = bundle.chat_template.render(messages, **tool_settings)
                prompt_ids = tuple(bundle.tokenizer.encode(prompt))
                prompt_tokens = len(prompt_ids)

                def admission_check():
                    cache_stats = (
                        engine.cache_stats()
                        if callable(getattr(engine, "cache_stats", None))
                        else {}
                    )
                    reused_tokens = 0
                    preview = getattr(engine, "preview_prefix_tokens", None)
                    if (
                        settings.cache_prompt
                        and callable(preview)
                        and (settings.cache_idle_slots or settings.parallel == 1)
                    ):
                        reused_tokens = preview(
                            prompt_ids,
                            cache_type_k=settings.cache_type_k,
                            cache_type_v=settings.cache_type_v,
                            context_length=manager.model_info().context_length,
                            minimum_tokens=settings.cache_reuse,
                            cache_idle_slots=settings.cache_idle_slots,
                            cache_namespace=request.state.cache_namespace,
                        )
                    return memory_admission.decide(
                        bundle,
                        max(prompt_tokens - reused_tokens, 0) + body.max_tokens,
                        key_bits=_cache_bits(settings.cache_type_k),
                        value_bits=_cache_bits(settings.cache_type_v),
                        speculative=settings.spec_type == "draft-mtp",
                        prefix_cache_bytes=int(
                            cache_stats.get(
                                "prefix_bytes", cache_stats.get("bytes", 0)
                            )
                        ),
                    )

                decision = admission_check()
                if decision.status is AdmissionStatus.REJECT:
                    return _error(
                        503,
                        decision.reason or "request exceeds unified-memory capacity",
                        "capacity_error",
                    )
            stream = jobs.schedule(
                lambda cancel: selected_engine.stream(
                    model=body.model,
                    messages=messages,
                    **tool_settings,
                    options=options,
                    cancel=cancel,
                    context_length=manager.model_info().context_length,
                    context_shift=settings.context_shift,
                    reasoning=effective_reasoning,
                    reasoning_budget=effective_reasoning_budget,
                    reasoning_format=settings.reasoning_format,
                    reasoning_preserve=settings.reasoning_preserve,
                    cache_prompt=settings.cache_prompt,
                    cache_reuse=settings.cache_reuse,
                    cache_entries=settings.parallel,
                    cache_idle_slots=settings.cache_idle_slots,
                    **({"cache_namespace": request.state.cache_namespace}
                       if isinstance(selected_engine, GenerationEngine) else {}),
                    cache_type_k=settings.cache_type_k,
                    cache_type_v=settings.cache_type_v,
                    spec_type=settings.spec_type,
                    spec_draft_n_max=settings.spec_draft_n_max,
                ),
                admission=admission_check,
                **({"prefix_preview": lambda: selected_engine.preview_request(
                    messages, options, namespace=request.state.cache_namespace,
                    context_length=manager.model_info().context_length,
                    context_shift=settings.context_shift, reasoning=effective_reasoning,
                    reasoning_budget=effective_reasoning_budget,
                    reasoning_preserve=settings.reasoning_preserve,
                    minimum_tokens=settings.cache_reuse)}
                   if settings.inference_mode in ACTOR_MODES
                   and isinstance(selected_engine, GenerationEngine) and settings.cache_prompt
                   else {}),
            )
        except QueueFullError:
            return _error(429, "generation queue is full", "rate_limit_error")
        except (RuntimeError, ValueError) as exc:
            return _error(400, str(exc), "invalid_request_error")
        preview = next((message["content"] for message in reversed(messages)
                        if message.get("role") == "user"
                        and isinstance(message.get("content"), str)), "")
        stream = _until_disconnected(
            request, monitor.observe(stream, monitor_principal(request), preview, body.max_tokens)
        )
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        if body.stream:
            try:
                first_event = await anext(stream)
            except ModelCapabilityUnsupported as exc:
                await stream.aclose()
                return _error(400, str(exc), "capability_error", code=exc.code)
            except RequestTimeoutError as exc:
                await stream.aclose()
                return _error(408, str(exc), "timeout_error")
            except Exception as exc:
                await stream.aclose()
                return StreamingResponse(
                    _streaming_failure(exc), media_type="text/event-stream"
                )
            return StreamingResponse(
                _sse(
                    request,
                    stream,
                    completion_id,
                    created,
                    body.model,
                    first_event=first_event,
                    include_usage=bool(body.stream_options and body.stream_options.include_usage),
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        content = ""
        reasoning_content = ""
        tool_calls = {}
        terminal: GenerationEvent | None = None
        try:
            async for event in stream:
                content += event.text
                reasoning_content += event.reasoning_content
                for delta in event.tool_calls or []:
                    index = delta["index"]
                    if index not in tool_calls:
                        tool_calls[index] = {"id": delta["id"], "type": "function",
                                             "function": {"name": delta["function"]["name"],
                                                          "arguments": ""}}
                    tool_calls[index]["function"]["arguments"] += (
                        delta["function"].get("arguments", ""))
                if event.finish_reason is not None:
                    terminal = event
        except ModelCapabilityUnsupported as exc:
            return _error(400, str(exc), "capability_error", code=exc.code)
        except RequestTimeoutError as exc:
            return _error(408, str(exc), "timeout_error")
        except Exception as exc:
            return _error(500, str(exc), "server_error")
        finally:
            await stream.aclose()
        metrics = terminal.metrics if terminal and terminal.metrics else {}
        prompt_tokens = int(metrics.get("prompt_tokens", 0))
        generated_tokens = int(metrics.get("generated_tokens", 0))
        cached_tokens = int(metrics.get("reused_prompt_tokens", 0) or 0)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": body.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content or (None if tool_calls else ""),
                    **({"tool_calls": [tool_calls[index] for index in sorted(tool_calls)]}
                       if tool_calls else {}),
                    **({"reasoning_content": reasoning_content} if reasoning_content else {}),
                },
                "finish_reason": terminal.finish_reason if terminal else "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": generated_tokens,
                "total_tokens": prompt_tokens + generated_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
            "mlx": metrics,
        }

    @app.post("/v1/embeddings")
    async def embeddings(
        body: EmbeddingRequest,
        auth: None | JSONResponse = authorization_dependency,
    ) -> Any:
        if auth is not None:
            return auth
        invalid = _validate_task_model(manager, body.model)
        if invalid is not None:
            return invalid
        service = services.get("embedding")
        if service is None:
            return _error(400, "the loaded model does not support embeddings", "capability_error")
        values = [body.input] if isinstance(body.input, str) else body.input
        formatting = {name: getattr(body, name) for name in ("instruction", "apply_prefix")
                      if name in body.model_fields_set}
        try:
            result = await _call_service(
                jobs,
                service,
                values,
                input_type=body.input_type,
                dimensions=body.dimensions,
                **formatting,
            )
        except QueueFullError:
            return _error(429, "task queue is full", "rate_limit_error")
        except RequestTimeoutError as exc:
            return _error(408, str(exc), "timeout_error")
        except Exception as exc:
            return _error(500, str(exc), "server_error")
        payload = result.to_dict() if hasattr(result, "to_dict") else result
        vectors = payload.get("embeddings", ())
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": index, "embedding": list(vector)}
                for index, vector in enumerate(vectors)
            ],
            "model": body.model,
            "usage": {
                "prompt_tokens": payload.get("prompt_tokens", 0),
                "total_tokens": payload.get("prompt_tokens", 0),
            },
            "mlx": {
                "dimensions": payload.get("dimensions"),
                "input_type": payload.get("input_type", body.input_type),
            },
        }

    @app.post("/v1/rerank")
    async def rerank_endpoint(
        body: RerankRequest,
        auth: None | JSONResponse = authorization_dependency,
    ) -> Any:
        if auth is not None:
            return auth
        invalid = _validate_task_model(manager, body.model)
        if invalid is not None:
            return invalid
        service = services.get("rerank")
        if service is None:
            return _error(400, "the loaded model does not support reranking", "capability_error")
        try:
            result = await _call_service(
                jobs,
                service,
                body.query,
                body.documents,
                instruction=body.instruction,
                top_k=body.top_n,
            )
        except QueueFullError:
            return _error(429, "task queue is full", "rate_limit_error")
        except RequestTimeoutError as exc:
            return _error(408, str(exc), "timeout_error")
        except Exception as exc:
            return _error(500, str(exc), "server_error")
        payload = result.to_dict() if hasattr(result, "to_dict") else result
        items = payload.get("items", ())
        return {
            "id": f"rerank-{uuid.uuid4().hex}",
            "object": "list",
            "model": body.model,
            "results": [dict(item) for item in items],
        }

    from mlx_one.server.classification import (
        install_classification_routes,
        install_token_classification_routes,
        install_zero_shot_routes,
    )

    install_classification_routes(app, manager, services, authorization_dependency)
    from mlx_one.server.batch1 import install_native_task_routes

    install_native_task_routes(app, manager, services, authorization_dependency)
    install_token_classification_routes(app, manager, services, authorization_dependency)
    install_zero_shot_routes(app, manager, services, authorization_dependency)
    from mlx_one.server.vad import install_vad_routes

    install_vad_routes(app, manager, services, authorization_dependency)
    from mlx_one.server.audio import install_audio_routes

    install_audio_routes(app, manager, jobs, services, authorization_dependency)
    from mlx_one.server.ocr import install_ocr_routes

    install_ocr_routes(app, manager, services, authorization_dependency)

    assets = Path(ui_dir) if ui_dir is not None else Path(str(files("mlx_one").joinpath("ui/dist")))

    @app.get("/{asset_path:path}", include_in_schema=False)
    async def static(asset_path: str) -> Any:
        root = assets.resolve()
        candidate = (root / asset_path).resolve()
        if candidate != root and root not in candidate.parents:
            return _error(404, "asset not found", "not_found_error")
        if candidate.is_file():
            return FileResponse(candidate)
        index = root / "index.html"
        if index.is_file():
            return FileResponse(index)
        return _error(503, "mlx-one UI assets are not installed", "server_error")

    return app


def _validate_task_model(manager: ModelManager, requested: str) -> JSONResponse | None:
    try:
        loaded = manager.model_info().id
    except RuntimeError:
        return _error(503, "no model is loaded", "capacity_error")
    if requested != loaded:
        return _error(404, f"model {requested!r} is not loaded", "invalid_request_error")
    return None


async def _call_service(
    scheduler: GenerationScheduler,
    service: Callable[..., Any],
    *args: Any,
    request: Request | None = None,
    **kwargs: Any,
) -> Any:
    cancel = threading.Event()
    try:
        parameters = inspect.signature(service).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "cancel" in parameters:
        kwargs["cancel"] = cancel
    worker = asyncio.create_task(
        asyncio.to_thread(
            scheduler.execute,
            lambda: service(*args, **kwargs),
            apply_timeout=True,
        )
    )
    try:
        while not worker.done():
            done, _ = await asyncio.wait({worker}, timeout=0.1)
            if done:
                break
            if request is not None and await request.is_disconnected():
                cancel.set()
                try:
                    await worker
                except Exception:
                    pass
                raise ClientDisconnected
        result = await worker
    except BaseException:
        cancel.set()
        raise
    return await result if inspect.isawaitable(result) else result


class ClientDisconnected(RuntimeError):
    pass


async def _resolve_message_images(
    messages: list[dict[str, Any]], resolver: ImageResolver
) -> list[dict[str, Any]]:
    references = [
        part["image_url"]["url"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    if len(references) > 4:
        raise MediaError("chat requests support at most four images")
    resolved = iter(await asyncio.gather(*(resolver.resolve(source) for source in references)))
    normalized: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            normalized.append(message)
            continue
        parts: list[dict[str, Any]] = []
        for part in content:
            if part.get("type") != "image_url":
                parts.append(part)
                continue
            image = next(resolved)
            encoded = base64.b64encode(image.content).decode("ascii")
            parts.append(
                {
                    **part,
                    "image_url": {
                        **part["image_url"],
                        "url": f"data:{image.media_type};base64,{encoded}",
                    },
                    "mlx_digest": image.source_digest,
                }
            )
        normalized.append({**message, "content": parts})
    return normalized


async def _until_disconnected(request, stream):
    """Cancel queued or active device work even while no tokens are emitted."""
    pending = None
    try:
        while True:
            pending = asyncio.create_task(anext(stream))
            while not pending.done():
                await asyncio.wait({pending}, timeout=0.1)
                if await request.is_disconnected():
                    raise ClientDisconnected("client disconnected")
            try:
                event = pending.result()
            except StopAsyncIteration:
                break
            pending = None
            yield event
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await stream.aclose()


async def _sse(
    request: Request,
    stream: AsyncIterator[GenerationEvent],
    completion_id: str,
    created: int,
    model: str,
    *,
    first_event: GenerationEvent | None = None,
    text_completion: bool = False,
    include_usage: bool = False,
) -> AsyncIterator[str]:
    first = True
    disconnected = False
    last_emitted = time.monotonic()
    try:
        async def events() -> AsyncIterator[GenerationEvent]:
            if first_event is not None:
                yield first_event
            async for item in stream:
                yield item

        async for event in events():
            if await request.is_disconnected():
                disconnected = True
                break
            if (not event.text and not event.reasoning_content and not event.tool_calls
                    and event.finish_reason is None and not first
                    and getattr(event, "progress", None) is None):
                if time.monotonic() - last_emitted >= 15:
                    heartbeat = {"id": completion_id, "object": "chat.completion.chunk",
                                 "created": created, "model": model,
                                 "choices": [{"index": 0, "delta": {"content": ""},
                                              "finish_reason": None}]}
                    yield f"data: {json.dumps(heartbeat, separators=(',', ':'))}\n\n"
                    last_emitted = time.monotonic()
                continue
            delta: dict[str, Any] = {}
            if first:
                delta["role"] = "assistant"
                first = False
            if event.text:
                delta["content"] = event.text
            if event.reasoning_content:
                delta["reasoning_content"] = event.reasoning_content
            if event.tool_calls:
                delta["tool_calls"] = event.tool_calls
            payload: dict[str, Any] = {
                "id": completion_id,
                "object": "text_completion" if text_completion else "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "text": event.text, "logprobs": None,
                     "finish_reason": event.finish_reason} if text_completion else
                    {"index": 0, "delta": delta, "finish_reason": event.finish_reason}
                ],
            }
            if getattr(event, "progress", None) is not None:
                payload["mlx_progress"] = event.progress
            if event.metrics is not None:
                payload["mlx"] = event.metrics
            yield f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
            last_emitted = time.monotonic()
            if include_usage and event.finish_reason is not None:
                metrics = event.metrics or {}
                prompt_tokens = int(metrics.get("prompt_tokens", 0))
                completion_tokens = int(metrics.get("generated_tokens", 0))
                cached_tokens = int(metrics.get("reused_prompt_tokens", 0) or 0)
                usage_payload = {"id": completion_id, "object": "chat.completion.chunk",
                                 "created": created, "model": model, "choices": [],
                                 "usage": {"prompt_tokens": prompt_tokens,
                                           "completion_tokens": completion_tokens,
                                           "total_tokens": prompt_tokens + completion_tokens,
                                           "prompt_tokens_details": {
                                               "cached_tokens": cached_tokens}}}
                yield f"data: {json.dumps(usage_payload, separators=(',', ':'))}\n\n"
    except Exception as exc:
        timeout = isinstance(exc, RequestTimeoutError)
        payload = {
            "error": {
                "message": str(exc) if timeout else "internal server error",
                "type": "timeout_error" if timeout else "server_error",
                "code": 408 if timeout else 500,
            }
        }
        yield f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
    finally:
        await stream.aclose()
    if not disconnected:
        yield "data: [DONE]\n\n"


def _error(
    status: int,
    message: str,
    error_type: str,
    *,
    headers: dict[str, str] | None = None,
    code: str | int | None = None,
) -> JSONResponse:
    if status >= 500:
        message = "internal server error"
    return JSONResponse(
        status_code=status,
        headers=headers,
        content={"error": {"message": message, "type": error_type,
                           "code": code if code is not None else status}},
    )


async def _streaming_failure(exc: Exception) -> AsyncIterator[str]:
    payload = {
        "error": {"message": "internal server error", "type": "server_error", "code": 500}
    }
    yield f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
    yield "data: [DONE]\n\n"


def _image_error_event(
    status: int, message: str, error_type: str, *, code: str | int | None = None
) -> str:
    if status >= 500:
        message = "internal server error"
    payload = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code if code is not None else status,
        }
    }
    return f"event: error\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


async def _image_sse(
    request: Request,
    payload: ImageGenerationRequest,
    engine: ImageEngine,
    timeout: float,
) -> AsyncIterator[str]:
    """Stream progress, then one result event, then ``[DONE]``."""
    try:
        async with aclosing(stream_image(request, payload, engine, timeout)) as events:
            async for kind, value in events:
                if kind == "progress":
                    yield f"event: progress\ndata: {json.dumps(value, separators=(',', ':'))}\n\n"
                    continue
                metadata = value.metadata
                timings = metadata.get("timings_seconds", {})
                body = {
                    "created": int(time.time()),
                    "data": [{"b64_json": base64.b64encode(value.png).decode("ascii")}],
                    "seed": metadata.get("seed"),
                    "width": metadata.get("width"),
                    "height": metadata.get("height"),
                    "elapsed_ms": round(float(timings.get("total", 0.0)) * 1000, 1),
                }
                yield f"event: result\ndata: {json.dumps(body, separators=(',', ':'))}\n\n"
    except ImageRequestAbandoned as exc:
        yield _image_error_event(exc.status, exc.message, "invalid_request_error")
    except DeviceQueueFullError:
        yield _image_error_event(429, "image generation queue is full", "rate_limit_error")
    except ImageMemoryError as exc:
        yield _image_error_event(503, str(exc), "server_error", code="insufficient_memory")
    except ValueError as exc:
        yield _image_error_event(400, str(exc), "invalid_request_error")
    except asyncio.CancelledError:
        raise
    except Exception:
        yield _image_error_event(500, "internal server error", "server_error")
    yield "data: [DONE]\n\n"
