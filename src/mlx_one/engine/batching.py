"""Dense batching contracts and packing, independent of HTTP and scheduling threads."""

from __future__ import annotations

import copy
import os
import time
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

from mlx_one.core.cache import KVCache, QuantizedKVCache
from mlx_one.engine.cache import CacheBundle
from mlx_one.engine.contracts import (
    BatchPlan,
    Phase,
    RunnerCapabilities,
    RunnerOutput,
    ScheduledSequence,
)
from mlx_one.engine.runners import CausalLMRunner
from mlx_one.engine.transactions import commit_evaluated, release_all


@dataclass(frozen=True)
class BatchingConfig:
    max_sequences: int = 1
    queue_size: int = 8
    timeout: float = 600.0
    prefill_chunk_size: int = 512
    max_scheduled_tokens: int = 2048
    max_prefill_tokens: int = 1024
    output_buffer_events: int = 32
    output_stall_timeout_s: float = 30.0
    admission_age_s: float = 2.0
    admission_policy: str = "deadline"
    task_transient_budget_bytes: int = 256*1024**2

    def __post_init__(self):
        for name in ("max_sequences", "queue_size", "prefill_chunk_size", "max_scheduled_tokens",
                     "max_prefill_tokens", "output_buffer_events", "task_transient_budget_bytes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.timeout < 0 or self.output_stall_timeout_s <= 0 or self.admission_age_s < 0:
            raise ValueError("invalid batching timeout or admission age")
        if self.admission_policy not in {"deadline", "cache_aware"}:
            raise ValueError("unsupported admission policy")


@dataclass
class ForwardRequest:
    bundle: Any
    token_ids: tuple[int, ...]
    cache: tuple[Any, ...]
    phase: str
    prompt_ids: tuple[int, ...]
    runtime: Any = None
    handle: Any = None
    request_id: str = ""
    model_epoch: int = 0
    generation: int = 0
    cancel: Any = None
    options: Any = None
    deadline: float | None = None
    return_all_logits: bool = False
    staged_verification: bool = False
    generated_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class GenerationProgress:
    generated_ids: tuple[int, ...]
    computed_len: int


def request_cancelled(request):
    expired = request.deadline is not None and time.monotonic() >= request.deadline
    if expired and request.cancel is not None:
        request.cancel.set()
    return expired or (request.cancel is not None and request.cancel.is_set())


class BatchScheduler:
    """Combined token budget, decode-first service, rotating prefill/decode fairness."""

    def __init__(self, config: BatchingConfig):
        self.config = config
        self._decode_cursor = self._prefill_cursor = 0
        self._single_budget_turn = 0

    def select(self, requests: list[ForwardRequest]) -> tuple[tuple[ForwardRequest, ...], ...]:
        cfg = self.config
        decodes = [r for r in requests if r.phase == "decode"]
        prefills = [r for r in requests if r.phase == "prefill"]
        budget = cfg.max_scheduled_tokens
        quantum = min(cfg.prefill_chunk_size, cfg.max_prefill_tokens, max(budget // 2, 1))
        if any(len(request.token_ids) > quantum for request in prefills):
            raise ValueError("prefill request exceeds the configured service quantum")
        reserved = min(quantum, min((len(r.token_ids) for r in prefills), default=0))
        if budget == 1 and decodes and prefills:
            self._single_budget_turn += 1
            reserved = self._single_budget_turn % 2
        if decodes:
            index = self._decode_cursor % len(decodes)
            decodes = decodes[index:] + decodes[:index]
        selected_decode = decodes[:max(budget - reserved, 0)]
        self._decode_cursor += len(selected_decode)
        budget -= len(selected_decode)
        if prefills:
            index = self._prefill_cursor % len(prefills)
            prefills = prefills[index:] + prefills[:index]
        selected_prefill = []
        prefill_budget = min(budget, cfg.max_prefill_tokens)
        for request in prefills:
            if len(request.token_ids) <= prefill_budget:
                selected_prefill.append(request)
                prefill_budget -= len(request.token_ids)
        self._prefill_cursor += max(len(selected_prefill), 1)
        return (*execution_groups(selected_decode),*execution_groups(selected_prefill))


def execution_groups(requests):
    """Partition state transition buckets without changing request ownership."""
    buckets = {}
    for request in requests:
        key = tuple(component.batch_key(len(request.token_ids))
                    if callable(getattr(component,"batch_key",None)) else None
                    for component in getattr(request,"cache",()))
        buckets.setdefault(key,[]).append(request)
    return tuple(tuple(rows) for rows in buckets.values())


def execute_compatible(runner, requests):
    """Qualification helpers use the same state buckets as actor scheduling."""
    if not requests or len({r.request_id for r in requests}) != len(requests):
        raise ValueError("execution buckets require unique nonempty request mappings")
    outputs = {}
    for group in execution_groups(requests):
        result=runner.execute(group)
        if result.request_ids != tuple(r.request_id for r in group):
            raise ValueError("execution bucket result mapping mismatch")
        for request_id,logits,count in zip(result.request_ids,result.logits,
                result.committed_token_counts,strict=True):
            if request_id in outputs:
                raise ValueError("duplicate execution bucket request")
            outputs[request_id]=(logits,count)
    return RunnerOutput(tuple(r.request_id for r in requests),
        tuple(outputs[r.request_id][0] for r in requests),
        tuple(outputs[r.request_id][1] for r in requests))


class _PackedCache:
    """Exact temporary buffers; offset is physical padded history, not model position."""

    def __init__(self, keys, values, offset, *, lengths=(), widths=(), compact_attention=False,
                 reference_attention=False, rope_offsets=None):
        self.keys, self.values, self.offset = keys, values, offset
        self.lengths,self.widths=lengths,widths
        self.rope_offsets = rope_offsets
        self.reference_attention = reference_attention
        if compact_attention:
            self.attend=self._attend_compact

    def _attend_compact(self,queries,keys,values,*,scale,position_ids):
        """Keep each INT8 row's reduction width identical to independent execution.

        QKV/MLP still execute in one batched model call. Only attention reductions
        exclude physical padding, whose zeros otherwise change FP32 reduction trees.
        """
        import mlx.core as mx

        from mlx_one.models.shared.execution import attention_matmul

        history=self.offset
        self.update(keys,values)
        output=mx.zeros(queries.shape,dtype=queries.dtype)
        repeats=queries.shape[1]//keys.shape[1]
        for row,(old,width) in enumerate(zip(self.lengths,self.widths,strict=True)):
            begin,end=history-old,history+width
            k, v = (t[row:row+1, :, begin:end] for t in (self.keys, self.values))
            q=queries[row:row+1,:,:width]
            if self.reference_attention:
                attended = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=None if width == 1 else "causal")
                output[row:row+1, :, :width] = attended
                continue
            k, v = (mx.repeat(t, repeats, axis=1) for t in (k, v))
            scores=attention_matmul(q,k.transpose(0,1,3,2))*scale
            allowed=mx.arange(old+width)[None,:] <= old+mx.arange(width)[:,None]
            scores=scores+mx.where(allowed,0.0,-float("inf"))
            probabilities=mx.softmax(scores,axis=-1,precise=True)
            output[row:row+1,:,:width]=attention_matmul(probabilities,v).astype(queries.dtype)
        return output

    def update(self, keys, values):
        import mlx.core as mx

        stop = self.offset + int(keys.shape[2])
        self.keys[:, :, self.offset:stop, :] = keys.astype(mx.float16)
        self.values[:, :, self.offset:stop, :] = values.astype(mx.float16)
        self.offset = stop
        return self.keys[:, :, :stop, :], self.values[:, :, :stop, :]


def _state(cache):
    if isinstance(cache, QuantizedKVCache):
        if (cache.key_bits is not None or cache.value_bits is not None
                or cache.key_dtype != "f16" or cache.value_dtype != "f16"):
            raise ValueError("batched dense execution requires unquantized KV")
        return cache._keys, cache._values
    if isinstance(cache, KVCache):
        return cache.keys, cache.values
    raise ValueError("unsupported dense cache layout")


def _append_tail(cache, width):
    """Gather the overwritten region into independent storage for rollback."""
    import mlx.core as mx

    offset = int(cache.offset)
    positions = mx.arange(offset, offset + width)
    return tuple((component, offset, mx.take(component, positions, axis=2))
                 for component in _state(cache))


def _restore_tails(tails):
    import mlx.core as mx

    restored = []
    for tail in tails:
        for component, offset, data in tail:
            component[:, :, offset:offset + data.shape[2], :] = data
            restored.append(component)
    if restored:
        mx.eval(*restored)


class BatchedDenseRunner(CausalLMRunner):
    """One evaluated forward for ragged dense requests, with atomic cache scatter."""

    def __init__(self, bundle=None):
        self.bundle = bundle
        self._sequences = {}
        self._validated_bundle = None
        if bundle is not None:
            self._validate_bundle(bundle)

    def _validate_bundle(self, bundle):
        if self._validated_bundle is bundle:
            return
        from mlx_one.engine.cache_planner import build_cache_plan
        from mlx_one.engine.modes import validate_mode

        validate_mode(bundle, build_cache_plan(bundle), "experimental_dense_batch")
        from mlx_one.engine.adapters import native_adapter

        self.adapter = native_adapter(bundle)
        self._validated_bundle = bundle

    def make_cache(self):
        from mlx_one.core.cache import configure_kv_caches
        from mlx_one.engine.cache import CacheBundle

        if self.bundle is None:
            raise ValueError("contract preparation requires a loaded bundle")
        return CacheBundle(configure_kv_caches(self.bundle.model.make_cache(), "f16", "f16"))

    def _execute(self, plan, phase):
        states = self._resolve(plan, phase)
        requests = tuple(ForwardRequest(
            self.bundle,
            (state.input_ids[slot.start_pos:slot.start_pos + slot.input_token_count]
             if phase == "prefill" else (state.generated_ids[-1],)),
            state.cache.entries, phase, state.input_ids, request_id=state.request_id,
            model_epoch=state.model_epoch, cancel=state.cancel)
            for state, slot in zip(states, plan.sequences, strict=True))
        try:
            result = self.execute(requests)
            for state, amount in zip(states, result.committed_token_counts, strict=True):
                if not state.cancel.is_set():
                    state.commit(amount)
            return result
        except BaseException as exc:
            for state in states:
                state.error = exc
                state.transition(Phase.FAILED)
                self.finalize(state)
            raise

    def capabilities(self):
        from mlx_one.engine.contracts import RequestKind

        return RunnerCapabilities(frozenset({RequestKind.TEXT}), batchable=True,
                                  chunked_prefill=True, family=(self.adapter.spec.architecture
                                      if hasattr(self, "adapter") else "native"),
                                  supported_state_kinds=("full_kv",),
                                  supports_batched_decode=True, supports_batched_prefill=True)

    def _execute_single_reference(self, request, ids, transient, started):
        """Run the unpadded model on a private draft and commit atomically."""
        import mlx.core as mx

        draft = CacheBundle(request.cache).clone()
        try:
            history, snapshot_bytes = draft.offset, draft.nbytes
            forward_started = time.perf_counter()
            output = self.adapter.forward(ids, cache=draft.entries)
            logits = output.logits
            if not request.return_all_logits and len(request.token_ids) > 1:
                logits = mx.asarray(logits[:, -1:], copy=True)
            mx.eval(logits)
            evaluated = time.perf_counter()
            commit_evaluated((request,), (draft,), specs=self.adapter.plan.state_specs)
            committed = time.perf_counter()
        finally:
            draft.release()
        width = len(request.token_ids)
        self.last_trace = {
            "phase": request.phase, "request_ids": [request.request_id], "batch_size": 1,
            "real_tokens": width, "padded_tokens": width, "padding_efficiency": 1.0,
            "history_lengths": [history],
            "transient_reserved_bytes": transient, "attention_reduction": "native-single-row",
            "history_pack_bytes": 0, "history_scatter_bytes": 0, "packed_history_bytes": 0,
            "snapshot_copy_bytes": snapshot_bytes, "pack_allocated_bytes": 0,
            "pack_graph_time_ms": (forward_started - started) * 1000,
            "forward_eval_time_ms": (evaluated - forward_started) * 1000,
            "stage_eval_time_ms": 0.0, "commit_time_ms": (committed - evaluated) * 1000,
            "gpu_sync_time_ms": None, "adapter_version": self.adapter.spec.adapter_version,
            "duration_ms": (committed - started) * 1000,
        }
        return RunnerOutput((request.request_id,), (logits,), (width,))

    def execute(self, requests: tuple[ForwardRequest, ...]) -> RunnerOutput:
        import mlx.core as mx

        if not requests:
            raise ValueError("cannot execute an empty batch")
        first = requests[0]
        self._validate_bundle(first.bundle)
        history = max(int(r.cache[0].offset) for r in requests)
        width = max(len(r.token_ids) for r in requests)
        count = len(requests)
        slots = []
        append_rows = []
        replacement_tokens = 0
        # Append-only is opt-in until it can recover from a deferred Metal
        # error; the full-history scatter is the safe default.
        append_enabled = os.environ.get("MLX_ONE_APPEND_ONLY_SCATTER", "0") == "1"
        native_scatter_enabled = (append_enabled
                                  and os.environ.get("MLX_ONE_NATIVE_KV_SCATTER", "0") == "1")
        for request in requests:
            if request.bundle is not first.bundle or request.phase != first.phase:
                raise ValueError("batch contains incompatible models or phases")
            if request.model_epoch != first.model_epoch or len(request.cache) != len(first.cache):
                raise ValueError("batch contains incompatible epochs or layers")
            offsets = {int(c.offset) for c in request.cache}
            if len(offsets) != 1:
                raise ValueError("layer cache offsets differ")
            length = request.cache[0].offset
            required = length + len(request.token_ids)
            capacity = ((required + KVCache.step - 1) // KVCache.step) * KVCache.step
            can_append = append_enabled
            for cache in request.cache:
                keys, values = _state(cache)
                if keys is not None and (int(keys.shape[0]) != 1 or keys.dtype != mx.float16
                                         or values.dtype != mx.float16):
                    raise ValueError("batched dense cache must be B=1 FP16")
                can_append = (can_append and keys is not None and values is not None
                              and required <= keys.shape[2] <= capacity
                              and required <= values.shape[2] <= capacity)
            append_rows.append(can_append)
            replacement_tokens += capacity
            slots.append(ScheduledSequence(request.request_id, request.phase,
                                            length, len(request.token_ids)))
        plan = BatchPlan(tuple(slots), sum(len(r.token_ids) for r in requests))
        reference_qwen2 = (self.adapter.spec.architecture == "qwen2"
                          and getattr(first.bundle.model, "_mlx_one_reference_first_math", False))
        config = self.adapter.activation_config
        specs = self.adapter.plan.layer_specs
        dim = self.adapter.spec.head_dim
        per_token = self.adapter.plan.bytes_per_token()
        transient = per_token * (count * (history + width) + replacement_tokens)
        arithmetic_scratch = 0
        if (getattr(first.bundle, "quantization", {}).get("bits") == 8
                and self.adapter.activation_dtype == "float16"):
            from mlx_one.models.shared.execution import attention_scratch_bound

            arithmetic_scratch = attention_scratch_bound(batch=count,
                heads=self.adapter.spec.query_heads, head_dim=dim, chunk=width, history=history)
            transient += arithmetic_scratch
        adapter_scratch = self.adapter.additional_transient_bytes(batch=count, chunk=width)
        transient += adapter_scratch
        packed = []
        staged = []
        started = time.perf_counter()
        with ExitStack() as stack:
            runtimes = {id(r.runtime): r.runtime for r in requests if r.runtime is not None}
            if len(runtimes) > 1:
                raise ValueError("batch spans cache managers")
            for runtime in runtimes.values():
                from mlx_one.engine.pressure import execution_forecast

                transient = execution_forecast(runtime, config, batch=count, chunk=width,
                    history=history, explicit_bytes=transient,
                    history_lengths=[r.cache[0].offset for r in requests],
                    widths=[len(r.token_ids) for r in requests], phase=first.phase)["bytes"]
                stack.enter_context(runtime.transient_reservation(transient))
            if reference_qwen2 and count == 1:
                return self._execute_single_reference(
                    first, mx.array([first.token_ids]), transient, started)
            ids = [[*r.token_ids, *([0] * (width - len(r.token_ids)))] for r in requests]
            positions = [[r.cache[0].offset + i if i < len(r.token_ids) else 0
                          for i in range(width)] for r in requests]
            mask = [[0] * (history - r.cache[0].offset) + [1] * r.cache[0].offset
                    + [1] * len(r.token_ids) + [0] * (width - len(r.token_ids)) for r in requests]
            pack_started = time.perf_counter()
            rope_offsets = (mx.array([r.cache[0].offset for r in requests], dtype=mx.int32)
                            if reference_qwen2 else None)
            for layer in range(len(first.cache)):
                spec = specs[layer]
                key_shape = (count, spec.num_kv_heads, history + width, spec.key_head_dim)
                value_shape = (count, spec.num_kv_heads, history + width,
                               spec.value_head_dim or spec.key_head_dim)
                keys = mx.zeros(key_shape, dtype=mx.float16)
                values = mx.zeros(value_shape, dtype=mx.float16)
                for row, request in enumerate(requests):
                    old_keys, old_values = _state(request.cache[layer])
                    length = request.cache[layer].offset
                    if length:
                        keys[row:row + 1, :, history - length:history, :] = (
                            old_keys[:, :, :length, :])
                        values[row:row + 1, :, history - length:history, :] = (
                            old_values[:, :, :length, :])
                packed.append(_PackedCache(keys, values, history,
                    lengths=tuple(r.cache[0].offset for r in requests),
                    widths=tuple(len(r.token_ids) for r in requests),
                    compact_attention=reference_qwen2 or bool(arithmetic_scratch)
                        and self.adapter.spec.architecture in {"qwen2","qwen3","llama"},
                    reference_attention=reference_qwen2, rope_offsets=rope_offsets))
            forward_started = time.perf_counter()
            output = self.adapter.forward(mx.array(ids), cache=tuple(packed),
                                        attention_mask=mx.array(mask),
                                        position_ids=mx.array(positions),
                                        contiguous_positions=True)
            native_ext = None
            native_all = native_scatter_enabled and all(append_rows)
            if native_all:
                try:
                    from mlx_one.mlxboost.native import _extension

                    native_ext = _extension()
                except Exception:
                    native_ext = None
            saved_tails = []
            if native_ext is not None or os.environ.get("MLX_ONE_TAIL_SNAPSHOT", "1") != "0":
                for request, append_only in zip(requests, append_rows, strict=True):
                    if append_only:
                        tail = tuple(entry for cache in request.cache
                                     for entry in _append_tail(cache, len(request.token_ids)))
                        saved_tails.append((request.cache[0], request.cache[0].offset, tail))
            # Metal can write the input buffers directly, so realize the independent
            # snapshots before staging any scatter. Reuse the forward evaluation boundary.
            mx.eval(output.logits, *(data for _, _, tail in saved_tails for _, _, data in tail))
            stage_started = time.perf_counter()
            stage_eval_seconds = 0.0
            native_results = []
            try:
                for row, request in enumerate(requests):
                    append_only = append_rows[row]
                    layers = []
                    staged.append(layers)
                    length = request.cache[0].offset
                    real = length + len(request.token_ids)
                    for original, cache in zip(request.cache, packed, strict=True):
                        replacement = copy.copy(original)
                        layers.append(replacement)
                        if append_only:
                            start, stop = history, history + len(request.token_ids)
                        else:
                            # Use the rounded fresh allocation when a row must grow.
                            replacement.reset()
                            start, stop = history - length, history + len(request.token_ids)
                        if append_only and native_ext is not None:
                            # The Metal scatter writes the new KV into the
                            # transaction-owned tail; only the offset advances.
                            replacement._offset = real
                        else:
                            selected_keys = cache.keys[row:row + 1, :, start:stop, :]
                            selected_values = cache.values[row:row + 1, :, start:stop, :]
                            replacement.update(selected_keys, selected_values)
                        if replacement.offset != real:
                            raise ValueError("scatter boundary mismatch")
                if native_ext is not None:
                    descriptor = native_ext.BatchDescriptor()
                    descriptor.row_indices = list(range(count))
                    descriptor.logical_positions = [int(r.cache[0].offset) for r in requests]
                    descriptor.valid_lengths = [len(r.token_ids) for r in requests]
                    descriptor.destination_offsets = [int(r.cache[0].offset) for r in requests]
                    descriptor.request_generations = [
                        int(r.generation or r.model_epoch) for r in requests]
                    descriptor.layer_count = len(first.cache)
                    descriptor.kv_heads = int(specs[0].num_kv_heads)
                    descriptor.head_dim = int(specs[0].key_head_dim)
                    descriptor.width = history + width
                    descriptor.history = history
                    for layer, cache in enumerate(packed):
                        k_destinations = [_state(request.cache[layer])[0] for request in requests]
                        v_destinations = [_state(request.cache[layer])[1] for request in requests]
                        native_results.append(
                            native_ext.kv_scatter(cache.keys, k_destinations, descriptor))
                        native_results.append(
                            native_ext.kv_scatter(cache.values, v_destinations, descriptor))
                compact_logits = []
                for row, request in enumerate(requests):
                    last = len(request.token_ids)
                    begin=0 if request.return_all_logits else last-1
                    logits = mx.zeros((1,last-begin,output.logits.shape[-1]),
                                      dtype=output.logits.dtype)
                    logits[...] = output.logits[row:row+1,begin:last]
                    compact_logits.append(logits)
                # One sync for the compact logits and native scatter; the
                # remaining scatter copies are evaluated by commit_evaluated.
                eval_started = time.perf_counter()
                mx.eval(*compact_logits, *native_results)
                stage_eval_seconds += time.perf_counter() - eval_started
            except BaseException:
                try:
                    _restore_tails(tail for _, _, tail in saved_tails)
                finally:
                    release_all(tuple(CacheBundle(tuple(layers)) for layers in staged))
                raise

            drafts = tuple(CacheBundle(tuple(layers)) for layers in staged)
            commit_started = time.perf_counter()
            commit_timings = {}
            try:
                commit_evaluated(requests, drafts, specs=self.adapter.plan.state_specs,
                                 timings=commit_timings)
            except BaseException:
                _restore_tails(tail for _, _, tail in saved_tails)
                raise
            else:
                # Commit can succeed for the batch while skipping cancelled rows.
                _restore_tails(tail for cache, offset, tail in saved_tails
                               if cache.offset == offset)
            finally:
                release_all(drafts)
            committed = time.perf_counter()
        history_scatter_bytes = per_token * sum(
            slot.start_pos for slot, append_only in zip(slots, append_rows, strict=True)
            if not append_only
        )
        delta_bytes = per_token * plan.total_scheduled_tokens
        append_count = sum(append_rows)
        scatter_mode = "full-history"
        if append_count:
            scatter_mode = "append-only" if append_count == count else "mixed"
        if native_ext is not None:
            scatter_mode = "native-metal-append"
        self.last_trace = {"phase": first.phase, "request_ids": [r.request_id for r in requests],
                           "batch_size": count,
                           "history_lengths": [s.start_pos for s in plan.sequences],
                           "real_tokens": plan.total_scheduled_tokens,
                           "padded_tokens": count * width,
                           "padding_efficiency": plan.total_scheduled_tokens / (count * width),
                           "transient_reserved_bytes": transient,
                           "arithmetic_scratch_bound_bytes": arithmetic_scratch,
                           "attention_reduction": "compact-real-row" if any(
                               callable(getattr(c,"attend",None)) for c in packed)
                               else "padded-batch",
                           "adapter_transient_bound_bytes": adapter_scratch,
                           "packed_history_bytes": per_token * count * history,
                           "history_pack_bytes": per_token * sum(s.start_pos for s in slots),
                           "history_scatter_bytes": history_scatter_bytes,
                           "kv_delta_write_bytes": delta_bytes,
                           "scatter_payload_bytes": history_scatter_bytes + delta_bytes,
                           "scatter_mode": scatter_mode,
                           "pack_allocated_bytes": per_token * count * (history + width),
                           "pack_graph_time_ms": (forward_started - pack_started) * 1000,
                           "forward_eval_time_ms": (stage_started - forward_started) * 1000,
                           "stage_eval_time_ms": (commit_started - stage_started) * 1000,
                           "stage_sync_time_ms": stage_eval_seconds * 1000,
                           "stage_python_time_ms": (
                               (commit_started - stage_started) - stage_eval_seconds) * 1000,
                           "commit_time_ms": (committed - commit_started) * 1000,
                           "commit_sync_time_ms": commit_timings.get("eval_ms", 0.0),
                           "commit_python_time_ms": (
                               (committed - commit_started) * 1000
                               - commit_timings.get("eval_ms", 0.0)),
                           "gpu_sync_time_ms": None,
                           "copy_accounting": "tensor payload bytes; device traffic unmeasured",
                           "replacement_cache_bytes": per_token * replacement_tokens,
                           "adapter_version": self.adapter.spec.adapter_version,
                           "duration_ms": (time.perf_counter() - started) * 1000}
        return RunnerOutput(tuple(r.request_id for r in requests),
                            tuple(compact_logits),
                            tuple(len(r.token_ids) for r in requests))
