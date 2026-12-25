"""Native greedy, sampled, batched, cancellable, and streaming text generation."""

from __future__ import annotations

import random
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

from mlx_one.text.loading import LoadedTextModel, load_text_model
from mlx_one.text.prompts import completion_token_ids
from mlx_one.text.sampling import select_token
from mlx_one.text.schemas import GenerationChunk, GenerationResult, TextGenerationOptions

CancelCheck = Callable[[], bool]
CacheCallback = Callable[[tuple[int, ...], tuple[object, ...]], None]


def _qualification_eos_ids(eos_ids, *, ignore_eos=False, runtime=None):
    if not ignore_eos:
        return eos_ids
    if not getattr(runtime, "harness_only", False):
        raise ValueError("fixed output EOS policy requires the qualification harness")
    return set()


def _decode_piece(tokenizer, token_ids, committed_text, *, final=False, harmony_prompt=None,
                  token_events_only=False):
    """Commit only stable text; incomplete byte sequences can revise trailing U+FFFD."""
    if token_events_only:
        return "", committed_text
    if harmony_prompt is not None:
        from mlx_one.text.harmony import final_text

        text = final_text(tokenizer, token_ids, prompt=harmony_prompt, final=final)
    else:
        text = tokenizer.decode(token_ids)
    stable = text if final else text.rstrip("\ufffd")
    if not stable.startswith(committed_text):
        raise RuntimeError("tokenizer revised previously committed streaming text")
    return stable[len(committed_text):], stable


def stream_generate(
    model: str | Path | LoadedTextModel,
    prompt: str,
    *,
    options: TextGenerationOptions | None = None,
    revision: str | None = None,
    offline: bool = False,
    cache_dir: str | Path | None = None,
    tokenizer_source: str | Path | None = None,
    adapter_path: str | Path | None = None,
    is_cancelled: CancelCheck | None = None,
    _cache_manager: object | None = None,
    _cache_namespace: str | None = None,
    _cooperative: bool = False,
    _prefill_chunk_size: int = 512,
    _spec_type: str = "none",
    _spec_draft_n_max: int = 3,
    _draft_bundle: object | None = None,
) -> Iterator[GenerationChunk]:
    """Yield native generation chunks for one prompt."""

    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be non-empty text")
    bundle = (
        model
        if isinstance(model, LoadedTextModel)
        else load_text_model(
            model,
            revision=revision,
            offline=offline,
            cache_dir=cache_dir,
            tokenizer_source=tokenizer_source,
            adapter_path=adapter_path,
        )
    )
    resolved = options or TextGenerationOptions()
    if _cache_manager is None:
        yield from _stream_bundle(bundle, prompt, resolved, is_cancelled,
            spec_type=_spec_type,spec_draft_n_max=_spec_draft_n_max,_draft_bundle=_draft_bundle)
        return
    from mlx_one.engine.cache_errors import PrefixReuseUnsupported
    from mlx_one.engine.cache_manager import CacheManager

    if not isinstance(_cache_manager, CacheManager):
        raise TypeError("_cache_manager must be a CacheManager")
    token_ids = tuple(int(value) for value in completion_token_ids(bundle, prompt))
    context_limit = bundle.context_length or _legacy_context_length(bundle)
    effective_prompt_tokens = len(token_ids) or 1
    if effective_prompt_tokens >= context_limit:
        raise ValueError("prompt leaves no room inside the model context window")
    if not token_ids and bundle.tokenizer.bos_token_id is None:
        raise ValueError("empty prompt requires a tokenizer BOS token")
    output_budget = min(resolved.max_tokens, context_limit - effective_prompt_tokens)
    if (_cache_manager.config.backend in {"paged", "hybrid"}
            or getattr(_cache_manager, "requested_mode", None) == "auto"):
        from mlx_one.engine.selection import validate_context_admission

        validate_context_admission(_cache_manager, len(token_ids), resolved.max_tokens)
    key_type, value_type = _cache_manager.config.key_type, _cache_manager.config.value_type
    handle = _cache_manager.create_handle(f"engine-{time.time_ns()}",
                                         key_type=key_type, value_type=value_type)
    handle.metadata["is_cancelled"] = is_cancelled
    if bundle.architecture == "inkling2_loop" and _spec_type == "draft-mtp":
        handle.metadata["inkling_speculation"] = True
    fingerprint = _cache_manager.fingerprint(namespace=_cache_namespace,
        key_type=key_type, value_type=value_type,
        prefill_chunk_tokens=_prefill_chunk_size if _cooperative else None,
        cold_enabled=_spec_type == "none")
    try:
        try:
            reused = _cache_manager.adopt_prefix(handle, fingerprint, token_ids)
        except PrefixReuseUnsupported:
            reused = 0
        requested = _cache_manager.estimate_growth(
            handle,
            prompt_tokens=effective_prompt_tokens,
            max_new_tokens=output_budget,
        )
        _cache_manager.reserve(
            handle,
            tokens=max(effective_prompt_tokens - reused, 0) + output_budget,
            requested_bytes=requested,
        )
        yield from _stream_bundle(
            bundle,
            prompt,
            resolved,
            is_cancelled,
            cache=handle.bundle.entries,
            cached_prompt_ids=token_ids[:reused],
            _cooperative=_cooperative, _prefill_chunk_size=_prefill_chunk_size,
            _cache_runtime=_cache_manager, _cache_handle=handle,
            spec_type=_spec_type,spec_draft_n_max=_spec_draft_n_max,
            _draft_bundle=_draft_bundle,
            on_cache_update=lambda tokens, _: _cache_manager.publish_prefix(
                handle, fingerprint, tokens
            ),
        )
        if handle.reservation is not None:
            _cache_manager.commit(
                handle.reservation,
                min(handle.bundle.allocated_nbytes, requested),
            )
    finally:
        if not handle.closed:
            _cache_manager.release(handle)


def stream_chat(
    model: LoadedTextModel,
    messages: Sequence[Mapping[str, str]],
    *,
    options: TextGenerationOptions | None = None,
    is_cancelled: CancelCheck | None = None,
    template_options: Mapping[str, object] | None = None,
    context_length: int | None = None,
    cache: tuple[object, ...] | None = None,
    cached_prompt_ids: Sequence[int] = (),
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    on_cache_update: CacheCallback | None = None,
    spec_type: str = "none",
    spec_draft_n_max: int = 3,
    speculative_stats: dict[str, int] | None = None,
    reasoning_budget: int = -1,
    yield_steps: bool = False,
    on_execution: Callable[[dict[str, object]], None] | None = None,
    _cooperative: bool = False,
    _prefill_chunk_size: int = 512,
    _cache_runtime: object | None = None,
    _cache_handle: object | None = None,
    _math_observer: object | None = None,
    _ignore_eos: bool = False,
    _yield_prefill_progress: bool = False,
    _token_events_only: bool = False,
) -> Iterator[GenerationChunk]:
    if model.chat_template is None:
        raise ValueError("loaded model has no chat-template layer")
    prepared = (_cache_handle.metadata.get("prepared_prompt")
                if _cache_handle is not None else None)
    prompt = (prepared.text if prepared is not None else
              model.chat_template.render(messages, **dict(template_options or {})))
    yield from _stream_bundle(
        model,
        prompt,
        options or TextGenerationOptions(),
        is_cancelled,
        context_length=context_length,
        cache=cache,
        cached_prompt_ids=cached_prompt_ids,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        on_cache_update=on_cache_update,
        spec_type=spec_type,
        spec_draft_n_max=spec_draft_n_max,
        speculative_stats=speculative_stats,
        reasoning_budget=reasoning_budget,
        yield_steps=yield_steps,
        on_execution=on_execution,
        _cooperative=_cooperative, _prefill_chunk_size=_prefill_chunk_size,
        _cache_runtime=_cache_runtime, _cache_handle=_cache_handle,
        _math_observer=_math_observer,
        _ignore_eos=_ignore_eos,
        _yield_prefill_progress=_yield_prefill_progress,
        _token_events_only=_token_events_only,
    )


def generate(
    model: str | Path | LoadedTextModel,
    prompt_or_prompts: str | Sequence[str],
    *,
    options: TextGenerationOptions | None = None,
    revision: str | None = None,
    offline: bool = False,
    cache_dir: str | Path | None = None,
    tokenizer_source: str | Path | None = None,
    adapter_path: str | Path | None = None,
) -> GenerationResult | tuple[GenerationResult, ...]:
    """Generate one completion or an independent batch of completions."""

    bundle = (
        model
        if isinstance(model, LoadedTextModel)
        else load_text_model(
            model,
            revision=revision,
            offline=offline,
            cache_dir=cache_dir,
            tokenizer_source=tokenizer_source,
            adapter_path=adapter_path,
        )
    )
    if isinstance(prompt_or_prompts, str):
        return _generate_one(bundle, prompt_or_prompts, options or TextGenerationOptions())
    prompts = tuple(prompt_or_prompts)
    if not prompts:
        raise ValueError("prompt batch cannot be empty")
    return tuple(
        _generate_one(bundle, prompt, options or TextGenerationOptions()) for prompt in prompts
    )


def _generate_one(
    bundle: LoadedTextModel, prompt: str, options: TextGenerationOptions
) -> GenerationResult:
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be non-empty text")
    started = time.perf_counter()
    prompt_ids = completion_token_ids(bundle, prompt)
    chunks = tuple(_stream_bundle(bundle, prompt, options, None))
    terminal = chunks[-1]
    content = tuple(chunk for chunk in chunks if chunk.token_id is not None)
    return GenerationResult(
        prompt=prompt,
        text="".join(chunk.text for chunk in chunks),
        prompt_tokens=len(prompt_ids) or 1,
        generation_tokens=len(content),
        finish_reason=terminal.finish_reason or "length",
        model=bundle.model_id,
        revision=bundle.revision,
        timings={"wall_seconds": time.perf_counter() - started},
    )


def _stream_bundle(bundle, prompt, options, is_cancelled, **settings):
    """Apply text stops even when a stop starts or ends inside a model token."""
    iterator = _stream_bundle_impl(bundle, prompt, options, is_cancelled, **settings)
    if not options.stop:
        yield from iterator
        return
    buffered = ""
    reply = None
    try:
        while True:
            try:
                chunk = iterator.send(reply)
            except StopIteration:
                return
            reply = None
            if not isinstance(chunk, GenerationChunk):
                # Cooperative forwards must receive the actor's reply unchanged.
                reply = yield chunk
                continue
            buffered += chunk.text
            matches = [buffered.find(stop) for stop in options.stop if stop in buffered]
            if matches:
                yield GenerationChunk(chunk.token_id, buffered[:min(matches)],
                                      chunk.generated_tokens, "stop")
                return
            if chunk.finish_reason is not None:
                yield GenerationChunk(chunk.token_id, buffered, chunk.generated_tokens,
                                      chunk.finish_reason, chunk.terminal_token_id)
                return
            hold = max((length for stop in options.stop for length in range(1, len(stop))
                        if buffered.endswith(stop[:length])), default=0)
            ready = buffered[:-hold] if hold else buffered
            buffered = buffered[-hold:] if hold else ""
            yield GenerationChunk(chunk.token_id, ready, chunk.generated_tokens)
    finally:
        iterator.close()


def _stream_bundle_impl(
    bundle: LoadedTextModel,
    prompt: str,
    options: TextGenerationOptions,
    is_cancelled: CancelCheck | None,
    *,
    context_length: int | None = None,
    cache: tuple[object, ...] | None = None,
    cached_prompt_ids: Sequence[int] = (),
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    on_cache_update: CacheCallback | None = None,
    spec_type: str = "none",
    spec_draft_n_max: int = 3,
    speculative_stats: dict[str, int] | None = None,
    reasoning_budget: int = -1,
    yield_steps: bool = False,
    on_execution: Callable[[dict[str, object]], None] | None = None,
    _cooperative: bool = False,
    _prefill_chunk_size: int = 512,
    _cache_runtime: object | None = None,
    _cache_handle: object | None = None,
    _forced_token_ids: tuple[int, ...] = (),
    _prepared_input_ids: tuple[int, ...] | None = None,
    _logits_processor: Callable | None = None,
    _draft_bundle: object | None = None,
    _math_policy: object | None = None,
    _math_observer: object | None = None,
    _ignore_eos: bool = False,
    _yield_prefill_progress: bool = False,
    _token_events_only: bool = False,
) -> Iterator[GenerationChunk]:
    import mlx.core as mx

    from mlx_one.core.cache import configure_kv_caches
    from mlx_one.engine.observation import current_observer
    from mlx_one.engine.optimization_policy import REFERENCE_MATH, math_execution
    from mlx_one.ops.logits import LogitsMode

    math_policy = _math_policy or getattr(_cache_runtime, "math_policy", REFERENCE_MATH)
    inkling = bundle.architecture == "inkling2_loop"
    inkling_draft = inkling and spec_type == "draft-mtp"
    if inkling and (_cache_runtime is None or _cooperative):
        raise ValueError("Inkling generation requires a managed native reference B1 request")
    gptoss_state = None
    boost_config = getattr(_cache_runtime, "mlxboost_config", None)
    gptoss_mlx_lm = getattr(boost_config, "gptoss_mlx_lm", False)
    if gptoss_mlx_lm or getattr(boost_config, "gptoss_prefill_sort", False):
        from mlx_one.mlxboost.gptoss import GPTOSSExperiment

        feature = "mlx_lm_moe" if gptoss_mlx_lm else "prefill_sort"
        gptoss_state = GPTOSSExperiment(frozenset({feature}))
    request_observer = _math_observer or current_observer()
    if on_execution is None:
        on_execution = request_observer

    cancelled = is_cancelled or (lambda: False)
    if _logits_processor is not None and spec_type != "none":
        raise ValueError("request-local logits processing requires nonspeculative generation")
    if spec_type not in {"none","draft-mtp","draft-model"} or spec_draft_n_max<1:
        raise ValueError("unsupported speculation policy or draft budget")
    if spec_type=="draft-mtp":
        from mlx_one.engine.speculation import validate_mtp

        validate_mtp(bundle,temperature=options.temperature)
    adaptive = None
    continuous_dspark = False
    if (inkling_draft and getattr(bundle.model, "continuous_dspark", False)
            and not getattr(bundle.model, "adaptive_verification", False)
            and reasoning_budget < 0 and not _forced_token_ids
            and math_policy == REFERENCE_MATH
            and getattr(_cache_runtime, "mode", None) != "native_optimized"
            and not getattr(request_observer, "capture_state", False)
            and not getattr(request_observer, "profile_math", False)):
        from mlx_one.models.language.inkling2.long_attention import _supported_gpu

        continuous_dspark = mx.default_device() == mx.gpu and _supported_gpu()
    if inkling_draft and getattr(bundle.model, "adaptive_verification", False):
        from mlx_one.models.language.inkling2.long_attention import _supported_gpu
        from mlx_one.models.language.inkling2.speculation import AdaptiveVerification

        if mx.default_device() == mx.gpu and _supported_gpu():
            adaptive = AdaptiveVerification()
    if spec_type=="draft-model":
        from mlx_one.engine.speculation import validate_external

        validate_external(bundle,_draft_bundle,temperature=options.temperature)
    tokenization_started = time.perf_counter()
    prepared = (_cache_handle.metadata.get("prepared_prompt")
                if _cache_handle is not None else None)
    prompt_ids = (list(_prepared_input_ids) if _prepared_input_ids is not None else
                  list(prepared.token_ids) if prepared is not None else
                  completion_token_ids(bundle, prompt))
    if on_execution is not None:
        on_execution({"kind": "tokenization", "duration_ms":
                      (time.perf_counter() - tokenization_started) * 1000})
    if not prompt_ids:
        bos = bundle.tokenizer.bos_token_id
        if bos is None:
            raise ValueError("empty prompt requires a tokenizer BOS token")
        prompt_ids = [bos]
    context_length = context_length or bundle.context_length or _legacy_context_length(bundle)
    if len(prompt_ids) >= context_length:
        raise ValueError("prompt leaves no room inside the model context window")
    maximum = min(options.max_tokens, context_length - len(prompt_ids))
    stop_tokens = tuple(tuple(bundle.tokenizer.encode(value)) for value in options.stop)
    if any(not value for value in stop_tokens):
        raise ValueError("stop sequences must encode to at least one token")
    pending: list[int] = []
    pending_times: deque[float] = deque()
    generated: list[int] = []
    decoded = ""
    harmony_prompt = prompt if bundle.architecture == "gpt_oss" else None
    hold = max((len(value) for value in stop_tokens), default=1)
    cached = tuple(int(value) for value in cached_prompt_ids)
    if cached and tuple(prompt_ids[: len(cached)]) != cached:
        raise ValueError("cached prompt does not prefix the rendered prompt")
    if cache is None:
        cache = configure_kv_caches(bundle.model.make_cache(), cache_type_k, cache_type_v)
    randomizer = random.Random(options.seed)
    tokens = list(prompt_ids)
    think_open = tuple(bundle.tokenizer.encode("<think>"))
    think_close = tuple(bundle.tokenizer.encode("</think>"))
    reasoning_active = bool(think_open and tuple(prompt_ids[-len(think_open) :]) == think_open)
    reasoning_count = 0
    forced_tokens: deque[int] = deque(_forced_token_ids)
    closing_reasoning = False
    if reasoning_active and reasoning_budget == 0:
        forced_tokens.extend(think_close)
        closing_reasoning = True
    emitted = 0
    finish_reason = "length"
    terminal_token_id = None
    eos_token_ids = set(bundle.eos_token_ids)
    if bundle.tokenizer.eos_token_id is not None:
        eos_token_ids.add(bundle.tokenizer.eos_token_id)
    if not eos_token_ids:
        config = getattr(bundle.model.config, "text_config", bundle.model.config)
        configured = getattr(config, "eos_token_id", None)
        if isinstance(configured, int) and not isinstance(configured, bool):
            eos_token_ids.add(configured)
        elif isinstance(configured, (list, tuple)):
            eos_token_ids.update(
                value
                for value in configured
                if isinstance(value, int) and not isinstance(value, bool)
            )
    eos_token_ids = _qualification_eos_ids(eos_token_ids, ignore_eos=_ignore_eos,
                                         runtime=_cache_runtime)
    produced = 0
    prompt_cache_published = False
    while produced < maximum:
        if cancelled():
            finish_reason = "stop"
            break
        current = tokens[len(cached) :] if produced == 0 else [tokens[-1]]
        if not current:
            raise ValueError("prompt cache must leave at least one token for prefill")
        phase = "prefill" if produced == 0 else "decode"
        if adaptive is not None and phase == "decode":
            decode_started = time.perf_counter()
        width = (_prefill_chunk_size if (_cooperative or _yield_prefill_progress)
                 and produced == 0 else
                 math_policy.prefill_chunk_size if produced == 0 and
                 math_policy.prefill_chunk_size is not None else len(current))
        if gptoss_mlx_lm and phase == "prefill":
            width = 2048
        if inkling and phase == "prefill":
            width = bundle.model.prefill_width(width, len(prompt_ids))
            if getattr(request_observer, "capture_state", False):
                width = min(width, 128)
        proposal = None
        # The last emitted token is the uncomputed anchor of the next round.
        # This round verifies it directly and emits only its successors.
        carried_anchor = continuous_dspark and phase == "decode" and maximum - produced > 1
        if carried_anchor:
            from mlx_one.models.language.inkling2.speculation import InklingProposal

            proposal = InklingProposal(
                bundle, cache, runtime=_cache_runtime, handle=_cache_handle,
                cancelled=cancelled, observer=on_execution,
            )
            depth = min(spec_draft_n_max, 3, maximum - produced - 1)
            proposal.allow_metal_replay = True
            proposal.propose_mtp(tokens[-1], None, depth)
        start = 0
        native_greedy_token = None
        while not carried_anchor and start < len(current):
            stop = min(start + width, len(current))
            if gptoss_mlx_lm and phase == "prefill" and len(current) - start > 1:
                # Match generate_step: prefill all but the final prompt token,
                # then use that last token for the first generation step.
                stop = min(stop, len(current) - 1)
            if (phase == "prefill" and _cache_runtime is not None
                    and getattr(_cache_runtime, "hybrid_state", False) and stop == len(current)):
                page = _cache_runtime.config.block_size_tokens
                boundary = (len(prompt_ids) - 1) // page * page
                aligned = boundary - cache[0].offset
                if 0 < aligned < stop - start:
                    stop = start + aligned
            boundary = (_cache_handle.metadata.get("semantic_boundary", 0)
                        if _cache_handle is not None and phase == "prefill" else 0)
            relative = boundary - len(cached)
            if start < relative < stop:
                stop = relative
            part = tuple(current[start:stop])
            start = stop
            if (math_policy != REFERENCE_MATH or
                    getattr(_cache_runtime, "mode", None) == "native_optimized"):
                from mlx_one.engine.modes import ModelCapabilityUnsupported

                precision = getattr(bundle.model, "_mlx_one_execution_policy", {})
                if precision.get("dtype") != "float16":
                    raise ModelCapabilityUnsupported(
                        "model precision changed after native math policy was frozen")
            forward_started = time.perf_counter()
            if _cooperative:
                from mlx_one.engine.batching import ForwardRequest

                output = yield ForwardRequest(bundle, part, cache, phase, tuple(prompt_ids),
                                              _cache_runtime, _cache_handle, options=options,
                                              generated_ids=tuple(tokens[len(prompt_ids):]))
            else:
                from contextlib import ExitStack

                from mlx_one.engine.block_kv import BlockKVCache
                from mlx_one.engine.cache import CacheBundle

                transactional = any(isinstance(entry, BlockKVCache) for entry in cache)
                staged = None
                grouped = (inkling and phase == "prefill" and len(part) > 128
                           and getattr(bundle.model, "group_prefill", False))
                try:
                    with ExitStack() as execution:
                        if _cache_runtime is not None:
                            from mlx_one.engine.pressure import execution_forecast

                            chunk = 128 if grouped else len(part)
                            history = cache[0].offset + (len(part) - chunk)
                            amount = execution_forecast(
                                _cache_runtime, bundle.model.config, batch=1,
                                chunk=chunk, history=history)["bytes"]
                            if grouped:
                                amount *= 2
                            if (gptoss_state is not None and phase == "prefill"
                                    and 16 <= len(part) <= (2048 if gptoss_mlx_lm else 1024)):
                                # Bound extra assignment/gather/reorder buffers for BF16 top-four.
                                amount += 16 * len(part) * 4 * 2880 * 2
                            if transactional:
                                amount += CacheBundle(cache).allocated_nbytes
                            execution.enter_context(_cache_runtime.transient_reservation(amount))
                        staged = CacheBundle(cache).clone() if transactional else None
                        if gptoss_state is not None:
                            from mlx_one.mlxboost.gptoss import _bind_gptoss

                            execution.enter_context(_bind_gptoss(gptoss_state))
                        forward_started = time.perf_counter()
                        with math_execution(math_policy, family=bundle.architecture,
                                            phase=phase, observer=request_observer):
                            mode = None
                            if math_policy.logits == "last_only" or inkling:
                                mode = (LogitsMode.NO_LOGITS if start < len(current) and
                                        not getattr(request_observer, "capture_state", False)
                                        else LogitsMode.LAST_ONLY)
                            kwargs = {"cache": staged.entries if staged else cache}
                            if inkling_draft:
                                kwargs["output_hidden_states"] = True
                            if mode is not None:
                                kwargs["logits_mode"] = mode
                            if grouped:
                                output = bundle.model.prefill_group(mx.array([part]),
                                                                    cancelled=cancelled, **kwargs)
                                if output is None:
                                    return
                            else:
                                output = bundle.model(mx.array([part]), **kwargs)
                            if mode is not None:
                                from mlx_one.engine.modes import ModelCapabilityUnsupported

                                if (output.last_hidden_state is None
                                        or output.last_hidden_state.shape[:2] != (1, len(part))):
                                    raise ModelCapabilityUnsupported(
                                        "native logits selection must retain complete hidden rows")
                                if (mode == LogitsMode.LAST_ONLY and (output.logits is None
                                        or output.logits.shape[:2] != (1, 1))):
                                    raise ModelCapabilityUnsupported(
                                        "native last-only logits must have shape [1,1,V]")
                                if mode == LogitsMode.NO_LOGITS and output.logits is not None:
                                    raise ModelCapabilityUnsupported(
                                        "unused intermediate logits must not be projected")
                            # NO_LOGITS is allowed only for unused intermediate chunks.
                            if output.logits is not None:
                                if inkling:
                                    state = [t for entry in cache for t in entry.tensors()]
                                    if (not forced_tokens and options.temperature == 0
                                            and _logits_processor is None):
                                        chosen = mx.argmax(output.logits[0, -1])
                                        mx.eval(chosen, state)
                                        native_greedy_token = int(chosen.item())
                                    else:
                                        mx.eval(output.logits, state)
                                else:
                                    mx.eval(output.logits)
                            else:
                                from mlx_one.engine.transactions import component_tensors

                                state = [tensor for entry in kwargs["cache"] for tensor in (
                                    entry.tensors() if inkling else component_tensors(entry))]
                                mx.eval(output.last_hidden_state, state)
                            if inkling_draft and grouped:
                                mx.eval(cache[0].draft.tensors())
                            elif inkling_draft and not cancelled():
                                from mlx_one.models.language.inkling2.speculation import (
                                    observe_draft,
                                )

                                observe_draft(bundle.model, output.hidden_states, cache[0].draft)
                        if cancelled():
                            return
                        if staged is not None:
                            for original, draft in zip(cache, staged.entries, strict=True):
                                original.replace_from(draft)
                finally:
                    if staged is not None:
                        staged.release()
            if _cache_handle is not None:
                _cache_handle.computed_tokens = cache[0].offset
                _cache_runtime.reconcile(_cache_handle)
                if boundary and cache[0].offset == boundary and not cancelled():
                    fingerprint = _cache_handle.metadata.get("fingerprint")
                    if fingerprint is not None:
                        _cache_runtime.stage_prefix(_cache_handle, fingerprint,
                                                    tuple(prompt_ids[:boundary]))
            if on_execution is not None:
                elapsed_ms = (time.perf_counter() - forward_started) * 1000
                event = {"kind": "forward", "phase": phase,
                              "duration_ms": getattr(output, "forward_duration_ms", elapsed_ms),
                              "at": time.perf_counter(),
                              "batch_size": getattr(output, "batch_size", 1),
                              "input_tokens": len(part), "logits_dtype": (str(output.logits.dtype)
                                  if output.logits is not None else "not_projected")}
                if gptoss_state is not None:
                    event["mlxboost_dispatch"] = dict(gptoss_state.dispatch)
                on_execution(event)
            if request_observer is not None and getattr(request_observer, "capture_bytes", False):
                request_observer({"kind": "cache_bytes",
                                  "bytes": sum(int(getattr(entry, "nbytes", 0))
                                               for entry in cache)})
            if request_observer is not None and getattr(request_observer, "capture_state", False):
                request_observer({"kind": "state", "logits": output.logits,
                                  "cache": cache, "input_ids": part, "phase": phase})
            if gptoss_mlx_lm and start < len(current):
                mx.clear_cache()
            if _yield_prefill_progress and start < len(current):
                yield GenerationChunk(None, "", emitted)
        if cancelled():
            if proposal is not None:
                proposal.close()
            return
        if on_cache_update is not None and produced == 0 and not prompt_cache_published:
            staged = (_cache_runtime.publish_staged_prefix(
                _cache_handle, maximum_entries=_cache_handle.metadata.get("maximum_prefix_entries"))
                if _cache_handle is not None else False)
            if not staged:
                on_cache_update(tuple(prompt_ids), cache)
            prompt_cache_published = True
        using_forced = bool(forced_tokens)
        if carried_anchor:
            candidates = proposal.candidates[1:]
            if not candidates:
                proposal.close()
                raise RuntimeError("Inkling DSpark returned no verified successor")
        else:
            logits = output.logits[0, -1]
            if _logits_processor is not None:
                logits = _logits_processor(tuple(tokens), logits)
            if native_greedy_token is not None:
                token = native_greedy_token
            elif request_observer is not None and getattr(request_observer, "profile_math", False):
                from mlx_one.ops.profiling import phase as math_phase

                with math_phase("sampling", observer=request_observer):
                    token = (forced_tokens.popleft() if using_forced else
                             select_token(logits, options, randomizer))
            else:
                token = (forced_tokens.popleft() if using_forced else
                         select_token(logits, options, randomizer))
            candidates = [token]
        step_yielded = False
        step_events=[]
        if spec_type=="draft-mtp" and not carried_anchor:
            depth = min(spec_draft_n_max, maximum - produced - 1)
            if adaptive is not None and phase == "decode":
                draft_started = time.perf_counter()
                adaptive.record_b1(draft_started - decode_started)
                depth = adaptive.choose(
                    min(depth, bundle.model.drafter.width - 1),
                    cache[0].offset, bundle.model.verify_panel_proofs,
                )
            if (produced+1<maximum and not forced_tokens
                    and depth
                    and not (inkling_draft and (
                        produced == 0 or using_forced or token in eos_token_ids))
                    and not (reasoning_active and reasoning_budget>=0)):
                from mlx_one.engine.speculation import SpeculativeProposal

                proposal_type = SpeculativeProposal
                if inkling_draft:
                    from mlx_one.models.language.inkling2.speculation import InklingProposal

                    proposal_type = InklingProposal
                proposal=proposal_type(bundle,cache,runtime=_cache_runtime,
                    handle=_cache_handle,cancelled=cancelled,observer=on_execution)
                proposal.propose_mtp(token, output.last_hidden_state[:, -1:], depth)
                if cancelled():
                    proposal.close()
                    return
                candidates=proposal.candidates or [token]
        if spec_type == "draft-mtp" and proposal is not None and speculative_stats is not None:
            for key, value in (("drafted_tokens", proposal.drafted),
                               ("accepted_draft_tokens", proposal.accepted)):
                speculative_stats[key] = speculative_stats.get(key, 0) + value
            if inkling_draft and getattr(proposal, "panel_used", False):
                speculative_stats["verified_panels"] = (
                    speculative_stats.get("verified_panels", 0) + 1
                )
            if inkling_draft and getattr(proposal, "panel_declined", False):
                speculative_stats["declined_panels"] = (
                    speculative_stats.get("declined_panels", 0) + 1
                )
            if inkling_draft and getattr(proposal, "fallback", False):
                speculative_stats["fallback_rounds"] = (
                    speculative_stats.get("fallback_rounds", 0) + 1
                )
            if carried_anchor:
                speculative_stats["continuous_rounds"] = (
                    speculative_stats.get("continuous_rounds", 0) + 1
                )
        if (spec_type=="draft-model" and produced+1<maximum and not forced_tokens
                and not (reasoning_active and reasoning_budget>=0)):
            from mlx_one.engine.speculation import (
                SpeculativeProposal,
                accept_verification,
                prepare_external,
            )

            proposal=SpeculativeProposal(bundle,cache,runtime=_cache_runtime,
                handle=_cache_handle,cancelled=cancelled,observer=on_execution)
            try:
                ids=prepare_external(proposal,_draft_bundle,tuple(tokens),token,
                                     min(spec_draft_n_max,maximum-produced-1))
                if cancelled():
                    proposal.close()
                    return
                if _cooperative:
                    from mlx_one.engine.batching import ForwardRequest

                    verified=yield ForwardRequest(bundle,ids,proposal.verified.entries,'prefill',
                        tuple(prompt_ids),return_all_logits=True,staged_verification=True)
                else:
                    verified=proposal._forward(ids,proposal.verified.entries,'verify')
                accept_verification(proposal,verified.logits)
                candidates=proposal.candidates
            except BaseException:
                proposal.close()
                raise
        before_produced=produced
        try:
            stopped = False
            for candidate in candidates[: maximum - produced]:
                if candidate in eos_token_ids:
                    finish_reason = "stop"
                    terminal_token_id = candidate
                    stopped = True
                    break
                tokens.append(candidate)
                produced += 1
                opened = bool(
                    think_open and tuple(tokens[-len(think_open) :]) == think_open
                )
                closed = bool(
                    think_close and tuple(tokens[-len(think_close) :]) == think_close
                )
                if opened:
                    reasoning_active = True
                    reasoning_count = 0
                elif closed:
                    reasoning_active = False
                    closing_reasoning = False
                elif reasoning_active and not using_forced:
                    reasoning_count += 1
                    if (
                        reasoning_budget >= 0
                        and reasoning_count >= reasoning_budget
                        and not closing_reasoning
                    ):
                        forced_tokens.extend(think_close)
                        closing_reasoning = True
                pending.append(candidate)
                pending_times.append(time.perf_counter())
                matched = next(
                    (
                        value
                        for value in stop_tokens
                        if len(pending) >= len(value)
                        and tuple(pending[-len(value) :]) == value
                    ),
                    None,
                )
                if matched is not None:
                    del pending[-len(matched) :]
                    for _ in matched:
                        pending_times.pop()
                    finish_reason = "stop"
                    stopped = True
                    break
                while len(pending) >= hold:
                    emitted += 1
                    generated.append(pending.pop(0))
                    sampled_at = pending_times.popleft()
                    if on_execution is not None:
                        on_execution({"kind": "token", "at": sampled_at, "token_id": generated[-1]})
                    piece, decoded = _decode_piece(bundle.tokenizer, generated, decoded,
                                                    harmony_prompt=harmony_prompt,
                                       token_events_only=_token_events_only)
                    step_yielded = True
                    event=GenerationChunk(generated[-1],piece,emitted)
                    if proposal is not None:
                        step_events.append(event)
                    else:
                        yield event
            if proposal is not None:
                committed = produced - before_produced
                # commit() counts the anchor and leaves the last sampled token pending.
                proposal.commit(committed + int(carried_anchor))
                if adaptive is not None and getattr(proposal, "panel_used", False) and committed:
                    # Include B1, draft, verification, and state commit in the cost.
                    adaptive.record_panel(depth, time.perf_counter() - decode_started, committed)
                    if speculative_stats is not None:
                        key = f"adaptive_{depth + 1}_row_panels"
                        speculative_stats[key] = speculative_stats.get(key, 0) + 1
                        key = "adaptive_committed_tokens"
                        speculative_stats[key] = speculative_stats.get(key, 0) + committed
        finally:
            if proposal is not None:
                proposal.close()
        if _cooperative and proposal is not None:
            from mlx_one.engine.batching import GenerationProgress

            yield GenerationProgress(tuple(tokens[len(prompt_ids):]),cache[0].offset)
        for event in step_events:
            yield event
        if stopped:
            break
        if yield_steps and not step_yielded:
            yield GenerationChunk(None, "", emitted)
    for current_token in pending:
        sampled_at = pending_times.popleft()
        if on_execution is not None:
            on_execution({"kind": "token", "at": sampled_at, "token_id": current_token})
        emitted += 1
        generated.append(current_token)
        piece, decoded = _decode_piece(bundle.tokenizer, generated, decoded,
                                       harmony_prompt=harmony_prompt,
                                token_events_only=_token_events_only)
        yield GenerationChunk(current_token, piece, emitted)
    trailing, _ = _decode_piece(bundle.tokenizer, generated, decoded, final=True,
                                harmony_prompt=harmony_prompt,
                                                    token_events_only=_token_events_only)
    yield GenerationChunk(None, trailing, emitted, finish_reason, terminal_token_id)


def _legacy_context_length(bundle: LoadedTextModel) -> int:
    config = getattr(bundle.model.config, "text_config", bundle.model.config)
    for name in ("max_position_embeddings", "max_context_length", "n_positions", "n_ctx"):
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    raise ValueError("model configuration does not declare a context length")
