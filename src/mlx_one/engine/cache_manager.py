"""Central cache ownership, prefix reuse, accounting, and reservations."""

from __future__ import annotations

import hashlib
import json
import platform
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from mlx_one.core.cache import configure_kv_caches
from mlx_one.engine.block_cache import BlockPool
from mlx_one.engine.block_kv import BlockKVCache
from mlx_one.engine.cache import CacheBundle
from mlx_one.engine.cache_errors import (
    CacheCapacityError,
    CacheOwnershipError,
    CacheReservationError,
    CacheTopologyUnsupported,
    KVQuantizationUnsupported,
    PrefixReuseUnsupported,
)
from mlx_one.engine.cache_planner import build_cache_plan
from mlx_one.engine.cache_specs import (
    CacheConfig,
    CacheFingerprint,
    CacheHandle,
    CacheMemoryStats,
    CacheReservation,
    ReservationState,
)
from mlx_one.engine.prefix_cache import BlockPrefixIndex, PrefixCache


class CacheManager:
    """Model-scoped owner of all cache state and capacity decisions."""

    def __init__(self, bundle: Any, config: CacheConfig | None = None, *, _planning=None) -> None:
        self.bundle = bundle
        self._last_state_observations: list[dict[str, Any]] = []
        self._last_precision_configuration: dict[str, str] | None = None
        self.config = config or CacheConfig()
        self.weight_identity = _planning.weight_identity if _planning else _model_identity(bundle)
        self._model_identity = (_planning._model_identity if _planning else
                                _digest(self.weight_identity + str(id(bundle.model))))
        self.plan = (_planning.plan if _planning else
                     build_cache_plan(bundle, block_size_tokens=self.config.block_size_tokens))
        self.has_hybrid_state = any(s.kind in {"conv", "recurrent"}
                                    for s in self.plan.state_specs)
        self.hybrid_state = (self.config.backend in {"hybrid", "paged"}
                             and self.has_hybrid_state)
        capacity = self.config.memory_budget_bytes or (2**63 - 1)
        from mlx_one.engine.arena import SegmentedPageArena

        pool_type = SegmentedPageArena if self.config.backend == "paged" else BlockPool
        self.block_pool = pool_type(
            capacity,
            block_tokens=self.config.block_size_tokens,
        )
        self.snapshot_prefix = PrefixCache(self.config.prefix_cache_budget_bytes)
        self.block_prefix = BlockPrefixIndex(
            self.config.prefix_cache_budget_bytes,
            block_tokens=self.config.block_size_tokens,
        )
        from mlx_one.engine.components import HybridPrefixIndex

        self.hybrid_prefix = HybridPrefixIndex(self.config.prefix_cache_budget_bytes,
                                              self.config.block_size_tokens)
        self.cold_prefix = None
        self._cold_artifacts = None
        if self.config.ssd_cache_directory:
            from mlx_one.engine.cold_prefix import ColdPrefixStore, _dense_specs
            from mlx_one.text.loading import LoadedTextModel, verified_cache_artifacts

            self.cold_prefix=ColdPrefixStore(self.config.ssd_cache_directory,
                budget_bytes=self.config.ssd_cache_budget_bytes,
                staging_bytes=self.config.ssd_staging_budget_bytes,
                max_entries=self.config.ssd_max_entries)
            if (isinstance(bundle, LoadedTextModel) and self.config.backend == "dense"
                    and self.plan.prefix_shareable and _dense_specs(self.plan.state_specs)):
                self._cold_artifacts = verified_cache_artifacts(bundle)
        self._handles: dict[str, CacheHandle] = {}
        self._reservations: dict[str, CacheReservation] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._transient_bytes = 0
        self._owner_token = uuid.uuid4().hex
        self._admission_failures = 0
        self._prefix_lookup_time_ms = 0.0
        self._allocation_time_ms = 0.0
        self.harness_only = False
        self.pressure = None
        self._capacity_snapshot = None
        self._capacity_sampled_at = -float("inf")
        self.capacity_diagnostics = {"status": "unverified", "reason": "not sampled"}
        parameters = getattr(bundle.model, "parameters", None)
        from mlx_one.engine.cache import array_nbytes

        self.model_bytes = array_nbytes(parameters()) if callable(parameters) else 0

    def fingerprint(
        self,
        *,
        key_type: str = "f16",
        value_type: str = "f16",
        context_tokens: int | None = None,
        namespace: str | None = None,
        rendering_options: dict[str, Any] | None = None,
        multimodal_identity: str | None = None,
        prefill_chunk_tokens: int | None = None,
        cold_enabled: bool = True,
    ) -> CacheFingerprint:
        from mlx_one.engine.adapters import ADAPTER_VERSION, quantization_identity
        from mlx_one.engine.reporting import tensor_dtypes

        config = getattr(self.bundle.model, "config", None)
        rope = {
            name: getattr(getattr(config, "text_config", config), name, None)
            for name in ("rope_theta", "rope_scaling", "rope_freq_constant", "rope_max_length")
        }
        template = getattr(getattr(self.bundle, "chat_template", None), "template", None)
        weight_dtypes = (tensor_dtypes(self.bundle.model.parameters())
                         if callable(getattr(self.bundle.model, "parameters", None)) else ())
        effective_context = context_tokens or self.plan.max_context_tokens
        quantization = quantization_identity(self.bundle)
        compatibility = None
        if (getattr(self, "_cold_artifacts", None) and cold_enabled and namespace
                and not namespace.startswith(("private:", "anonymous:", "principal:"))
                and key_type == value_type == "f16" and multimodal_identity is None):
            compatibility = self._persistent_compatibility(
                namespace, effective_context, rope, template, rendering_options,
                weight_dtypes, quantization, prefill_chunk_tokens)
        fingerprint = CacheFingerprint(
            model_id=str(self.bundle.model_id),
            revision=self.bundle.revision,
            model_identity=self._model_identity,
            adapter_identity=getattr(self.bundle, "adapter_identity", None),
            tokenizer_identity=(
                getattr(self.bundle, "tokenizer_identity", None)
                or _object_identity(self.bundle.tokenizer)
            ),
            template_identity=_digest(template or ""),
            topology_digest=self.plan.topology_digest,
            key_type=key_type,
            value_type=value_type,
            context_tokens=effective_context,
            rope_identity=_digest(json.dumps(rope, sort_keys=True, default=str)),
            namespace=namespace or f"private:{uuid.uuid4().hex}",
            special_tokens_identity=_digest(json.dumps({
                name: getattr(self.bundle.tokenizer, name, None)
                for name in ("bos_token_id", "eos_token_id", "pad_token_id", "special_tokens_map",
                             "added_tokens_decoder", "special_tokens")},
                sort_keys=True, default=str)),
            rendering_identity=_digest(json.dumps(
                rendering_options or {}, sort_keys=True, default=str)),
            multimodal_identity=multimodal_identity,
            execution_identity=_digest(json.dumps({
                "mode": getattr(self, "mode", None),
                "weight_dtypes": weight_dtypes,
                "eos": getattr(self.bundle, "eos_token_ids", ()),
                "native_adapter": ADAPTER_VERSION,
                "weight_quantization": quantization,
            }, sort_keys=True)),
            cold_compatibility=compatibility,
            cold_enabled=cold_enabled,
        )
        return (replace(fingerprint, cold_source_digest=fingerprint.digest)
                if compatibility is not None else fingerprint)

    def _persistent_compatibility(self, namespace, context, rope, template, rendering,
                                  dtypes, quantization, prefill_chunk_tokens):
        import mlx.core as mx

        from mlx_one.engine.adapters import ADAPTER_VERSION
        from mlx_one.engine.cold_prefix import PERSISTENT_PREFIX_ABI, canonical_json
        from mlx_one.engine.optimization_policy import REFERENCE_MATH

        if not self._supports_cold_execution():
            return None
        policy = getattr(self, "math_policy", REFERENCE_MATH)
        model_type = type(self.bundle.model)
        try:
            device = mx.default_device() if hasattr(mx, "default_device") else None
            return canonical_json({
                "abi": PERSISTENT_PREFIX_ABI,
                "artifacts": self._cold_artifacts,
                "revision": self.bundle.revision,
                "architecture": self.bundle.architecture,
                "model_implementation": f"{model_type.__module__}.{model_type.__qualname__}",
                "namespace_sha256": _digest(namespace),
                "rope": rope,
                "context_tokens": context,
                "template_sha256": _digest(template or ""),
                "rendering_sha256": _digest(canonical_json(rendering or {})),
                "eos_token_ids": self.bundle.eos_token_ids,
                "layout": self.plan.topology_digest,
                "kv_format": {"keys": "f16", "values": "f16", "batch": 1},
                "execution": {
                    "mode": "reference_dense", "math_policy": policy.to_dict(),
                    "prefill_chunk_tokens": prefill_chunk_tokens,
                    "weight_dtypes": dtypes, "weight_quantization": quantization,
                    "adapter_abi": ADAPTER_VERSION, "mlx": version("mlx"),
                    "mlx_one": version("mlx-one"),
                    "platform": platform.platform(),
                    "device": mx.device_info().get("architecture") if device == getattr(
                        mx, "gpu", None) and device is not None else "cpu",
                },
            })
        except (PackageNotFoundError, TypeError, ValueError, RuntimeError):
            return None

    def _supports_cold_execution(self):
        if self.cold_prefix is None:
            return False
        from mlx_one.engine.cold_prefix import _dense_specs
        from mlx_one.engine.optimization_policy import REFERENCE_MATH

        return (self.config.backend == "dense" and self.plan.prefix_shareable
                and _dense_specs(self.plan.state_specs)
                and not hasattr(self.bundle, "processor")
                and getattr(self, "mode", None) in {None, "reference_dense"}
                and getattr(getattr(self, "batching_config", None), "max_sequences", 1) == 1
                and getattr(self, "math_policy", REFERENCE_MATH) == REFERENCE_MATH)

    def create_handle(
        self,
        request_id: str,
        *,
        sequence_id: str | None = None,
        key_type: str = "f16",
        value_type: str = "f16",
    ) -> CacheHandle:
        started = time.perf_counter()
        with self._lock:
            self._ensure_open()
            backend = self.config.backend
            if getattr(self.bundle, "architecture", None) == "inkling2_loop" and (
                    backend != "dense" or key_type != "bf16" or value_type != "bf16"):
                raise CacheTopologyUnsupported("Inkling requires reference dense BF16 cache")
            if backend == "paged":
                from mlx_one.engine.paged import PagedKVCache

                if key_type != value_type or key_type not in {"f16", "bf16", "q4_0", "q8_0"}:
                    raise KVQuantizationUnsupported("paged KV requires matched precision")
                bits = {"q4_0": 4, "q8_0": 8}.get(key_type)
                if bits is not None and not self.harness_only:
                    from mlx_one.engine.selection import qualification_matches

                    if not qualification_matches(self, "quantized_paged_kv"):
                        raise KVQuantizationUnsupported(
                            "quantized paged KV requires quality evidence")
                if self.hybrid_state:
                    from mlx_one.engine.components import hybrid_components

                    if bits is not None or key_type != "f16":
                        raise KVQuantizationUnsupported("hybrid paging requires FP16 KV")
                    entries = hybrid_components(self.bundle, key_type, pool=self.block_pool)
                else:
                    entries = tuple(PagedKVCache(self.block_pool, layer_id=spec.layer_id,
                                            dtype="bfloat16" if key_type == "bf16" else "float16",
                                            bits=bits) for spec in self.plan.layer_specs)
            elif backend == "block":
                self._validate_block_backend(key_type, value_type)
                entries = tuple(BlockKVCache(self.block_pool, layer_id=spec.layer_id)
                                for spec in self.plan.layer_specs)
            elif backend == "hybrid":
                from mlx_one.engine.components import hybrid_components

                if key_type not in {"f16", "bf16"} or key_type != value_type:
                    raise KVQuantizationUnsupported("hybrid batching requires floating KV")
                entries = hybrid_components(self.bundle, key_type)
            else:
                entries = configure_kv_caches(
                    tuple(self.bundle.model.make_cache()), key_type, value_type
                )
            handle_id = f"cache-{uuid.uuid4().hex}"
            handle = CacheHandle(
                handle_id,
                request_id,
                sequence_id or request_id,
                self.plan,
                CacheBundle(entries),
                backend,
            )
            handle.metadata.update({"key_type": key_type, "value_type": value_type,
                                    "manager_id": self._owner_token})
            elapsed = (time.perf_counter() - started) * 1000
            handle.metadata["allocation_time_ms"] = elapsed
            self._allocation_time_ms += elapsed
            self._handles[handle_id] = handle
            return handle

    def estimate_growth(
        self,
        handle: CacheHandle,
        *,
        prompt_tokens: int,
        max_new_tokens: int,
    ) -> int:
        self._validate_handle(handle)
        uncached = max(prompt_tokens - handle.prefix_tokens_reused, 0)
        tokens = uncached + max(max_new_tokens, 0)
        key_type = str(handle.metadata.get("key_type", "f16"))
        value_type = str(handle.metadata.get("value_type", "f16"))
        if getattr(self.bundle, "architecture", None) == "inkling2_loop":
            amount = self.bundle.model.configure_request_cache(
                handle.bundle.entries, prompt_tokens + max_new_tokens,
                speculative=bool(handle.metadata.get("inkling_speculation")))
            handle.metadata["admission_request"] = {
                "prompt_tokens": prompt_tokens, "requested_output_tokens": max_new_tokens,
                "estimated_kv_growth_bytes": amount, "total_growth_bytes": amount}
            return amount
        key_bits = _cache_bits(key_type)
        value_bits = _cache_bits(value_type)
        if handle.backend in {"block", "paged"}:
            width = self.config.block_size_tokens * (16 if handle.backend == "paged" else 1)
            tokens = ((tokens + width - 1) // width) * width
        elif tokens:
            step = 256
            tokens = ((tokens + step - 1) // step) * step
        amount = self.plan.bytes_per_token(key_bits=key_bits, value_bits=value_bits) * tokens
        if handle.backend == "dense" and key_bits == value_bits == 16:
            from mlx_one.engine.cache import cache_allocated_nbytes

            total = max(prompt_tokens, 0) + max(max_new_tokens, 0)
            total = ((total + 255) // 256) * 256
            existing_kv = sum(cache_allocated_nbytes(entry)
                for spec, entry in zip(self.plan.state_specs, handle.bundle.entries, strict=True)
                if spec.kind in {"full_kv", "sliding_kv"})
            amount = max(self.plan.bytes_per_token() * total - existing_kv, 0)
        carry_growth = 0
        if self.has_hybrid_state:
            from mlx_one.engine.cache import cache_allocated_nbytes

            existing_carries = sum(cache_allocated_nbytes(entry)
                for spec, entry in zip(self.plan.state_specs, handle.bundle.entries, strict=True)
                if spec.kind in {"conv", "recurrent"})
            carry_growth = max(self.plan.carry_bytes() - existing_carries, 0)
        if handle.backend == "paged" and key_bits < 16:
            # FP16 scales+biases per 32 scalars plus floating tails and sealing overlap.
            amount = sum((s.num_kv_heads or 0) * tokens * sum(
                ((dim + 31) // 32) * (32 * key_bits // 8 + 4)
                for dim in (s.key_head_dim or 0, s.value_head_dim or s.key_head_dim or 0))
                for s in self.plan.layer_specs)
            amount += self.plan.bytes_per_token() * self.config.block_size_tokens * 16
        amount += carry_growth
        handle.metadata["admission_request"] = {
            "prompt_tokens": prompt_tokens, "requested_output_tokens": max_new_tokens,
            "estimated_kv_growth_bytes": max(amount - carry_growth, 0),
            "estimated_hybrid_carry_growth_bytes": carry_growth,
            "total_growth_bytes": amount}
        return amount

    def _host_capacity(self, amount, *, transient=False):
        from mlx_one.engine.admission import check_host_capacity

        check_host_capacity(self, amount, transient=transient)

    def _capacity_rejection(self, reason, *, retryable, stage):
        from mlx_one.engine.admission import _publish

        record = dict(self.capacity_diagnostics, decision="reject", stage=stage,
                      rejection_reason=reason, retryable=retryable)
        _publish(self, record)
        return CacheCapacityError(reason, retryable=retryable)

    def reserve(
        self,
        handle: CacheHandle,
        *,
        tokens: int,
        requested_bytes: int | None = None,
    ) -> CacheReservation:
        with self._lock:
            self._validate_handle(handle)
            if (
                handle.reservation is not None
                and handle.reservation.state is not ReservationState.RELEASED
            ):
                raise CacheReservationError("cache handle already owns a reservation")
            amount = requested_bytes
            if amount is None:
                amount = self.estimate_growth(handle, prompt_tokens=tokens, max_new_tokens=0)
            if amount < 0:
                raise ValueError("reserved cache bytes cannot be negative")
            self._host_capacity(amount)
            if self.pressure is not None:
                try:
                    self.pressure.shed(self)
                    stats = self.stats()
                    self.pressure.admission(amount,
                                            owner_physical=stats.physical_bytes + self.model_bytes,
                                            outstanding=stats.reserved_bytes)
                except Exception as error:
                    from mlx_one.engine.admission import _publish

                    _publish(self, dict(self.capacity_diagnostics, decision="reject",
                        stage="pressure", rejection_reason=str(error),
                        retryable=getattr(error, "retryable", False),
                        error_type=type(error).__name__))
                    raise
            available = self.available_bytes()
            if available is not None and amount > available:
                self.clear_prefixes()
                self.block_pool.discard_free()
                available = self.available_bytes()
            if available is not None and amount > available:
                self._admission_failures += 1
                budget = self.config.memory_budget_bytes or 0
                if amount > budget:
                    raise self._capacity_rejection(
                        "request exceeds the configured cache budget",
                        retryable=False, stage="cache-budget")
                raise self._capacity_rejection("request does not fit the available cache budget",
                                               retryable=True, stage="cache-budget")
            reservation = CacheReservation(
                f"reservation-{uuid.uuid4().hex}", handle.handle_id, amount, tokens
            )
            reservation.manager_id = self._owner_token
            reservation.state = ReservationState.GRANTED
            handle.reservation = reservation
            handle.reserved_bytes = amount
            handle.metadata["reservation_base_bytes"] = handle.bundle.allocated_nbytes
            self._reservations[reservation.reservation_id] = reservation
            return reservation

    def commit(self, reservation: CacheReservation, allocated_bytes: int = 0) -> None:
        with self._lock:
            current = self._require_reservation(reservation)
            if current.state is not ReservationState.GRANTED:
                raise CacheReservationError("only a granted reservation may be committed")
            if allocated_bytes < 0 or allocated_bytes > current.requested_bytes:
                raise CacheReservationError("committed bytes exceed the reservation")
            current.committed_bytes = allocated_bytes
            current.state = ReservationState.COMMITTED
            handle = self._handles[current.handle_id]
            handle.reserved_bytes = max(current.requested_bytes - allocated_bytes, 0)

    def reconcile(self, handle: CacheHandle) -> None:
        with self._lock:
            if handle.reservation is not None:
                current = handle.reservation
                base = int(handle.metadata.get("reservation_base_bytes", 0))
                allocated = max(handle.bundle.allocated_nbytes - base, 0)
                current.committed_bytes = min(allocated, current.requested_bytes)
                handle.reserved_bytes = max(current.requested_bytes - allocated, 0)

    @contextmanager
    def transient_reservation(self, amount: int):
        with self._lock:
            if amount < 0:
                raise ValueError("transient bytes cannot be negative")
            self._host_capacity(amount, transient=True)
            if self.pressure is not None:
                try:
                    self.pressure.shed(self)
                    stats = self.stats()
                    self.pressure.forward(amount,
                                          owner_physical=stats.physical_bytes + self.model_bytes,
                                          outstanding=stats.reserved_bytes)
                except Exception as error:
                    from mlx_one.engine.admission import _publish

                    _publish(self, dict(self.capacity_diagnostics, decision="reject",
                        stage="pressure", rejection_reason=str(error),
                        retryable=getattr(error, "retryable", False),
                        error_type=type(error).__name__))
                    raise
            available = self.available_bytes()
            if available is not None and amount > available:
                self.clear_prefixes()
                self.block_pool.discard_free()
                available = self.available_bytes()
            if available is not None and amount > available:
                raise self._capacity_rejection(
                    "temporary dense batch buffers exceed cache budget",
                    retryable=False, stage="cache-budget")
            self._transient_bytes += amount
        try:
            yield
        finally:
            with self._lock:
                self._transient_bytes -= amount

    def release_reservation(self, reservation: CacheReservation) -> None:
        with self._lock:
            if reservation.manager_id != self._owner_token:
                raise CacheReservationError("reservation belongs to another manager")
            if reservation.state is ReservationState.RELEASED:
                return
            current = self._require_reservation(reservation)
            current.state = ReservationState.RELEASED
            handle = self._handles.get(current.handle_id)
            if handle is not None:
                handle.reserved_bytes = 0
                handle.reservation = None
            self._reservations.pop(current.reservation_id, None)

    def adopt_prefix(
        self,
        handle: CacheHandle,
        fingerprint: CacheFingerprint,
        tokens: tuple[int, ...],
        *,
        minimum_tokens: int = 1,
    ) -> int:
        started = time.perf_counter()
        fallback_reason = "no_compatible_prefix"
        try:
            with self._lock:
                self._validate_handle(handle)
                handle.metadata["fingerprint"] = fingerprint
                callback = handle.metadata.get("is_cancelled")
                if handle.metadata.get("cancelled") or callable(callback) and callback():
                    fallback_reason = "cancelled"
                    return 0
                if fingerprint.multimodal_identity is not None:
                    fallback_reason = "unsupported_identity"
                    raise PrefixReuseUnsupported("multimodal prefix restoration is unavailable")
                if not self.config.prefix_cache_enabled:
                    fallback_reason = "disabled"
                    return 0
                if self.hybrid_state:
                    match = self.hybrid_prefix.lookup(fingerprint, tokens)
                    if match is None or match[0] < minimum_tokens:
                        if match is not None:
                            match[1].release()
                        return 0
                    reused, replacement = match
                    from mlx_one.engine.lifecycle import adopt_snapshot

                    if not adopt_snapshot(self,handle,replacement):
                        return 0
                elif handle.backend == "dense":
                    if not self.plan.prefix_shareable:
                        raise PrefixReuseUnsupported(
                            "hybrid model prefix restoration is unqualified"
                        )
                    # Snapshot + transactional trim can coexist until evaluated.
                    with self.transient_reservation(self.snapshot_prefix.retained_nbytes * 2):
                        match = self.snapshot_prefix.longest_prefix(
                            (fingerprint,), tokens, minimum_tokens=minimum_tokens
                        )
                        if match is not None:
                            import mlx.core as mx

                            from mlx_one.engine.transactions import component_tensors

                            try:
                                tensors = [t for c in match[1].entries
                                           for t in component_tensors(c)]
                                mx.eval(*tensors)
                            except BaseException:
                                match[1].release()
                                raise
                    if match is None:
                        return self._adopt_cold(handle,fingerprint,tokens,minimum_tokens)
                    matched_tokens, bundle = match
                    if handle.metadata.get("cancelled") or callable(callback) and callback():
                        bundle.release()
                        fallback_reason = "cancelled"
                        return 0
                    handle.bundle.release()
                    handle.bundle = bundle
                    reused = len(matched_tokens)
                else:
                    match = self.block_prefix.lookup(
                        fingerprint, tokens, minimum_tokens=minimum_tokens
                    )
                    if match is None:
                        return 0
                    if len(match.layer_references) != len(handle.bundle.entries):
                        for layer in match.layer_references:
                            for reference in layer:
                                reference.close()
                        raise CacheTopologyUnsupported(
                            "prefix layer count does not match cache plan"
                        )
                    staged = []
                    try:
                        for cache, references in zip(handle.bundle.entries, match.layer_references,
                                                     strict=True):
                            draft = (cache.empty() if callable(getattr(cache, "empty", None))
                                     else BlockKVCache(self.block_pool, layer_id=cache.layer_id))
                            draft.adopt(references)
                            staged.append(draft)
                    except BaseException:
                        for layer in match.layer_references:
                            for reference in layer:
                                if not reference.closed:
                                    reference.close()
                        raise
                    old = handle.bundle
                    handle.bundle = CacheBundle(tuple(staged))
                    old.release()
                    reused = match.token_count
                    handle.metadata["shared_blocks"] = match.block_count
                handle.prefix_tokens_reused = reused
                handle.computed_tokens = reused
                return reused
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            with self._lock:
                self._prefix_lookup_time_ms += elapsed
                if self._handles.get(handle.handle_id) is handle:
                    handle.metadata["prefix_lookup_time_ms"] = elapsed
                    from mlx_one.engine.observation import current_observer

                    observer = current_observer()
                    if observer is not None:
                        reused = handle.prefix_tokens_reused
                        index = (self.hybrid_prefix if self.hybrid_state else
                                 self.snapshot_prefix if handle.backend == "dense" else
                                 self.block_prefix)
                        stats = index.stats()
                        observer({"kind": "prefix_lookup", "prefix_lookup_ms": elapsed,
                                  "matched_tokens": reused, "reused_tokens": reused,
                                  "effective_prefill_tokens": len(tokens) - reused,
                                  "logical_cache_bytes": stats["bytes"],
                                  "retained_cache_bytes": stats.get("retained_bytes",
                                                                    stats["bytes"]),
                                  "cache_entry_count": stats["entries"],
                                  "evictions": stats["evictions"],
                                  "fallback_reason": None if reused else fallback_reason})

    def _adopt_cold(self,handle,fingerprint,tokens,minimum):
        if (not self._supports_cold_execution() or not fingerprint.cold_enabled
                or handle.metadata["key_type"] != "f16" or handle.metadata["value_type"] != "f16"):
            return 0
        from mlx_one.engine.lifecycle import adopt_snapshot

        try:
            with self.transient_reservation(self.cold_prefix.staging):
                match = self.cold_prefix.lookup(fingerprint, tokens, self.plan.state_specs,
                                                minimum=minimum)
                if match is None:
                    return 0
                count, staged = match
                if not adopt_snapshot(self, handle, staged):
                    return 0
                handle.prefix_tokens_reused=count
                handle.metadata["prefix_storage_tier"]="ssd"
                return count
        except (CacheCapacityError, CacheReservationError):
            return 0

    def _publish_cold(self,handle,fingerprint,tokens,*,snapshot=None):
        if (not self._supports_cold_execution() or not fingerprint.cold_enabled
                or handle.metadata.get("key_type")!="f16"
                or handle.metadata.get("value_type")!="f16"):
            return False
        callback=handle.metadata.get("is_cancelled")
        def cancelled():
            return (self._closed or handle.closed or handle.metadata.get("cancelled")
                or callable(callback) and callback()
                or self._handles.get(handle.handle_id) is not handle)
        owned=snapshot if snapshot is not None else handle.bundle
        amount=owned.allocated_nbytes*4+len(tokens)*16+65536
        if amount>self.cold_prefix.staging:
            self.cold_prefix.rejections+=1
            return False
        from mlx_one.engine.cold_prefix import _INVALID_SNAPSHOT

        try:
            with self.transient_reservation(amount):
                return self.cold_prefix.put(fingerprint, tokens, owned, self.plan.state_specs,
                                            cancelled=cancelled)
        except (*_INVALID_SNAPSHOT, CacheCapacityError, CacheReservationError):
            self.cold_prefix.rejections += 1
            return False

    def preview_prefix(self,fingerprint,tokens,*,minimum_tokens=1):
        if not self.config.prefix_cache_enabled or fingerprint.multimodal_identity is not None:
            return 0
        if self.hybrid_state:
            count=self.hybrid_prefix.preview(fingerprint,tokens)
        elif not self.plan.prefix_shareable:
            return 0
        elif self.config.backend in {"block","paged"}:
            count=self.block_prefix.longest_prefix_tokens(
                fingerprint,tokens,minimum_tokens=minimum_tokens)
        else:
            count=self.snapshot_prefix.longest_prefix_tokens(
                (fingerprint,),tokens,minimum_tokens=minimum_tokens)
        cold=(self.cold_prefix.preview(fingerprint,tokens,minimum=minimum_tokens)
              if self._supports_cold_execution() else 0)
        return max(count,cold) if max(count,cold)>=minimum_tokens else 0

    def stage_prefix(self, handle, fingerprint, tokens):
        with self._lock:
            self._validate_handle(handle)
            if (handle.backend != "dense" or not self.plan.prefix_shareable
                    or not self.config.prefix_cache_enabled
                    or "staged_prefix" in handle.metadata
                    or any(c.offset != len(tokens) for c in handle.bundle.entries)):
                return False
            amount = handle.bundle.allocated_nbytes * 2
            if amount > self.config.prefix_cache_budget_bytes:
                handle.metadata["publication_rejections"] = (
                    handle.metadata.get("publication_rejections", 0) + 1)
                return False
            resources = ExitStack()
            try:
                resources.enter_context(self.transient_reservation(amount))
                snapshot = handle.bundle.snapshot()
                resources.callback(snapshot.release)
                import mlx.core as mx

                def tensors(value):
                    if isinstance(value, dict):
                        return [t for v in value.values() for t in tensors(v)]
                    if isinstance(value, (tuple, list)):
                        return [t for v in value for t in tensors(v)]
                    return [value] if getattr(value, "dtype", None) is not None else []
                mx.eval(*(t for entry in snapshot.entries for t in tensors(vars(entry))))
                handle.metadata["staged_prefix"] = (fingerprint, tokens, snapshot, resources)
                return True
            except BaseException:
                resources.close()
                raise

    def publish_staged_prefix(self, handle, *, maximum_entries=None):
        with self._lock:
            self._validate_handle(handle)
            staged = handle.metadata.pop("staged_prefix", None)
            if staged is None:
                return False
            fingerprint, tokens, snapshot, resources = staged
            try:
                callback = handle.metadata.get("is_cancelled")
                if (handle.metadata.get("cancelled") or callable(callback) and callback()
                        or any(c.offset != len(tokens) for c in snapshot.entries)):
                    return False
                stored = self.snapshot_prefix.put((fingerprint,), tokens, snapshot)
                stored = self._publish_cold(handle,fingerprint,tokens,snapshot=snapshot) or stored
                if stored and maximum_entries is not None:
                    self.snapshot_prefix.limit_entries(maximum_entries)
                handle.metadata["prefix_publications"] = (
                    handle.metadata.get("prefix_publications", 0) + int(stored))
                return stored
            finally:
                resources.close()

    def publish_prefix(
        self,
        handle: CacheHandle,
        fingerprint: CacheFingerprint,
        tokens: tuple[int, ...],
        *,
        maximum_entries: int | None = None,
    ) -> bool:
        with self._lock:
            self._validate_handle(handle)
            if not self.config.prefix_cache_enabled or not tokens:
                return False
            cancellation = handle.metadata.get("is_cancelled")
            if (handle.metadata.get("cancelled") or (callable(cancellation) and cancellation())
                    or fingerprint.multimodal_identity is not None
                    or any(int(cache.offset) != len(tokens) for cache in handle.bundle.entries)):
                return False
            handle.computed_tokens = len(tokens)
            if self.hybrid_state:
                return self.publish_hybrid_boundary(handle, tokens)
            if handle.backend == "dense":
                if not self.plan.prefix_shareable:
                    return False
                with self.transient_reservation(handle.bundle.nbytes):
                    stored = self.snapshot_prefix.put((fingerprint,), tokens, handle.bundle)
                handle.metadata["prefix_publications"] = (
                    handle.metadata.get("prefix_publications", 0) + int(stored))
                handle.metadata["publication_rejections"] = (
                    handle.metadata.get("publication_rejections", 0) + int(not stored))
                if stored and maximum_entries is not None:
                    self.snapshot_prefix.limit_entries(maximum_entries)
                return self._publish_cold(handle,fingerprint,tokens) or stored
            layers = tuple(cache.full_block_refs for cache in handle.bundle.entries)
            stored = self.block_prefix.publish(fingerprint, tokens, layers) > 0
            handle.metadata["prefix_publications"] = (
                handle.metadata.get("prefix_publications", 0) + int(stored))
            return stored

    def publish_hybrid_boundary(self, handle, prompt_ids):
        with self._lock:
            self._validate_handle(handle)
            callback = handle.metadata.get("is_cancelled")
            offset = handle.bundle.offset
            fp = handle.metadata.get("fingerprint")
            if (not self.hybrid_state or not self.config.prefix_cache_enabled or fp is None
                    or fp.multimodal_identity is not None or not offset
                    or offset % self.config.block_size_tokens or offset > len(prompt_ids)
                    or (callable(callback) and callback()) or handle.metadata.get("cancelled")
                    or any(c.offset != offset for c in handle.bundle.entries)):
                return False
            tokens=tuple(prompt_ids[:offset])
            return self.hybrid_prefix.put(fp,tokens,handle.bundle)

    def release(self, handle: CacheHandle) -> None:
        with self._lock:
            if handle.closed and handle.metadata.get("manager_id") == self._owner_token:
                return
            self._validate_handle(handle)
            error = None
            staged = handle.metadata.pop("staged_prefix", None)
            operations = []
            if staged is not None:
                operations.append(staged[3].close)
            if handle.reservation is not None:
                operations.append(lambda: self.release_reservation(handle.reservation))
            def observe():
                from mlx_one.engine.reporting import describe_cache

                self._last_state_observations = describe_cache(handle.bundle.entries, self.plan)
                self._last_precision_configuration = {
                    "key_type": str(handle.metadata["key_type"]),
                    "value_type": str(handle.metadata["value_type"])}
            operations.extend([observe, handle.bundle.release])
            for operation in operations:
                try:
                    operation()
                except BaseException as exc:
                    error = error or exc
            handle.closed = True
            self._handles.pop(handle.handle_id, None)
            if error is not None:
                raise error

    def precision_configuration(self) -> dict[str, str] | None:
        with self._lock:
            configurations = {(str(h.metadata["key_type"]), str(h.metadata["value_type"]))
                              for h in self._handles.values()}
            if len(configurations) == 1:
                key, value = next(iter(configurations))
                return {"key_type": key, "value_type": value}
            if configurations:
                return {"key_type": "mixed", "value_type": "mixed"}
            return self._last_precision_configuration

    def state_observations(self) -> list[dict[str, Any]]:
        from mlx_one.engine.reporting import describe_cache

        with self._lock:
            live = [layer for handle in self._handles.values()
                    for layer in describe_cache(handle.bundle.entries, self.plan)]
            return live or list(self._last_state_observations)

    def available_bytes(self) -> int | None:
        if self.config.memory_budget_bytes is None:
            return None
        stats = self.stats()
        return max(
            self.config.memory_budget_bytes
            - stats.physical_bytes
            - stats.reserved_bytes,
            0,
        )

    def stats(self) -> CacheMemoryStats:
        with self._lock:
            handles = tuple(self._handles.values())
            logical = sum(item.bundle.nbytes for item in handles)
            allocated = sum(item.bundle.allocated_nbytes for item in handles)
            reserved = sum(item.reserved_bytes for item in handles) + self._transient_bytes
            if self.config.backend in {"block", "paged"}:
                blocks = self.block_pool.stats()
                prefix = self.block_prefix.stats()
                physical = blocks["physical_bytes"]
                pinned = blocks["pinned_bytes"]
                if self.hybrid_state:
                    from mlx_one.engine.cache import cache_allocated_nbytes

                    prefix = self.hybrid_prefix.stats()
                    live_carries = sum(cache_allocated_nbytes(c) for h in handles
                                       for c in h.bundle.entries
                                       if getattr(c, "kind", None) in {"conv","recurrent"})
                    prefix_carries = sum(cache_allocated_nbytes(c)
                        for b, _ in self.hybrid_prefix.entries.values() for c in b.entries
                        if getattr(c, "kind", None) in {"conv","recurrent"})
                    physical += live_carries + prefix_carries
                    pinned += prefix_carries
                    blocks["live_bytes"] += live_carries + prefix_carries
                    prefix = {**prefix, "bytes": pinned}
            else:
                blocks = {
                    "block_total": 0,
                    "block_free": 0,
                    "block_live": 0,
                    "block_prefix": 0,
                    "block_shared": 0,
                }
                prefix = (self.hybrid_prefix.stats() if self.config.backend == "hybrid"
                          else self.snapshot_prefix.stats())
                retained = prefix.get("retained_bytes", prefix["bytes"])
                physical = allocated + retained
                pinned = retained
            return CacheMemoryStats(
                budget_bytes=self.config.memory_budget_bytes,
                logical_bytes=logical,
                allocated_bytes=allocated,
                physical_bytes=physical,
                prefix_bytes=prefix.get("retained_bytes", prefix["bytes"]),
                reserved_bytes=reserved,
                pinned_bytes=pinned,
                evictable_bytes=blocks.get("evictable_bytes",
                                          prefix.get("retained_bytes", prefix["bytes"])),
                active_handles=len(handles),
                block_total=blocks["block_total"],
                block_free=blocks["block_free"],
                block_live=blocks["block_live"],
                block_prefix=blocks["block_prefix"],
                block_shared=blocks["block_shared"],
                retained_free_bytes=blocks.get("retained_free_bytes", 0),
                unique_live_physical_bytes=blocks.get("live_bytes", allocated),
                shared_page_savings_bytes=blocks.get("shared_page_savings_bytes", 0),
                prefix_metadata_bytes=prefix.get("metadata_bytes", 0),
                prefix_entries=prefix["entries"],
                prefix_hits=prefix["hits"],
                prefix_misses=prefix["misses"],
                prefix_evictions=prefix["evictions"],
                prefix_tokens_reused=prefix.get("tokens_reused", 0),
                admission_failures=self._admission_failures,
                prefix_lookup_time_ms=self._prefix_lookup_time_ms,
                allocation_time_ms=self._allocation_time_ms,
            )

    def clear_prefixes(self) -> None:
        with self._lock:
            error = None
            for index in (self.snapshot_prefix, self.block_prefix, self.hybrid_prefix):
                try:
                    index.clear()
                except BaseException as exc:
                    error = error or exc
            if error is not None:
                raise error

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            error = None
            for operation in [*(lambda h=h: self.release(h) for h in self._handles.values()),
                              self.clear_prefixes, self.block_pool.clear]:
                try:
                    operation()
                except BaseException as exc:
                    error = error or exc
            self._closed = True
            if error is not None:
                raise error

    def _validate_block_backend(self, key_type: str, value_type: str) -> None:
        if key_type != "f16" or value_type != "f16":
            raise KVQuantizationUnsupported("block KV currently supports f16 keys and values only")
        if self.plan.architecture != "qwen2" or not self.plan.block_compatible:
            raise CacheTopologyUnsupported(
                "block KV is currently qualified only for dense Qwen2/Qwen2.5 text models"
            )

    def _validate_handle(self, handle: CacheHandle) -> None:
        self._ensure_open()
        if handle.closed or self._handles.get(handle.handle_id) is not handle:
            raise CacheOwnershipError("cache handle is closed or owned by another manager")

    def _require_reservation(self, reservation: CacheReservation) -> CacheReservation:
        current = self._reservations.get(reservation.reservation_id)
        if current is not reservation:
            raise CacheReservationError("unknown cache reservation")
        return current

    def _ensure_open(self) -> None:
        if self._closed:
            raise CacheOwnershipError("cache manager is closed")


def _cache_bits(value: str) -> int:
    return {"q4_0": 4, "q8_0": 8}.get(value, 16)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _object_identity(value: Any) -> str:
    return _digest(f"{type(value).__module__}.{type(value).__qualname__}:{id(value)}")


def _model_identity(bundle: Any) -> str:
    root = Path(getattr(bundle, "path", "."))
    files = []
    if root.is_dir():
        for pattern in ("config.json", "*.safetensors", "*.safetensors.index.json"):
            for path in sorted(root.glob(pattern)):
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                files.append((path.name, digest.hexdigest()))
    payload = {
        "model": str(bundle.model_id),
        "revision": bundle.revision,
        "path": str(root.resolve()),
        "files": files,
        "config": repr(getattr(bundle.model, "config", None)),
    }
    return _digest(json.dumps(payload, sort_keys=True, default=str))
