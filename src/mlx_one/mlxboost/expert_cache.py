"""Byte-bounded expert residency over the packed GPT-OSS checkpoint.

Each layer owns a preallocated stacked slot tensor per projection/component.
A miss reads one expert's packed rows with positioned reads and copies them
into a free slot.  The forward runs the stock ``gather_qmm`` directly over the
stacked slots with remapped router indices, so no per-call ``mx.stack`` copy is
needed.  Slots stay leased until the layer output is evaluated; eviction only
touches unleased slots.  When a forward selects more unique experts than the
budget holds (restricted-budget prefill), the layer falls back to a temporary
stack of direct reads, which is the staging buffer charged by admission.
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_one.mlxboost.expert_index import ExpertIndex

_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_COMPONENTS = ("weight", "scales", "bias")


class ExpertCacheError(RuntimeError):
    """Raised when the cache cannot satisfy a residency request."""


class _LayerCache:
    def __init__(self, capacity: int, shapes: dict, num_experts: int) -> None:
        if capacity < 1:
            raise ExpertCacheError("expert cache needs at least one slot per layer")
        self.capacity = capacity
        self.num_experts = num_experts
        self.slots: OrderedDict[int, int] = OrderedDict()
        self.free = list(range(capacity))
        self.leased: set[int] = set()
        self.stacked = {
            projection: {
                "weight": mx.zeros((capacity, *shapes["weight"]), dtype=mx.uint32),
                "scales": mx.zeros((capacity, *shapes["scales"]), dtype=mx.uint8),
                "bias": mx.zeros((capacity, *shapes["bias"]), dtype=mx.bfloat16),
            }
            for projection in _PROJECTIONS
        }
        # expert -> slot, fixed for the fully resident case and updated on
        # every restricted-budget fetch.  The fully resident forward gathers
        # this table on the GPU, so it never reads routing back to the host.
        self.slot_table = (
            mx.arange(num_experts, dtype=mx.int32)
            if capacity == num_experts
            else mx.full((num_experts,), -1, dtype=mx.int32)
        )
        mx.eval(
            [t for projection in self.stacked.values() for t in projection.values()]
            + [self.slot_table]
        )

    def find(self, expert: int) -> int | None:
        slot = self.slots.get(expert)
        if slot is not None:
            self.slots.move_to_end(expert)
        return slot

    def allocate(self, expert: int, tensors: dict, slot: int | None = None) -> int:
        if slot is None:
            if self.free:
                slot = self.free.pop()
            else:
                slot = None
                for candidate, candidate_slot in self.slots.items():
                    if candidate_slot not in self.leased:
                        slot = candidate_slot
                        del self.slots[candidate]
                        break
                if slot is None:
                    raise ExpertCacheError("all expert slots are leased")
        elif slot in self.free:
            self.free.remove(slot)
        # Fill every component before publishing the expert -> slot mapping.
        # A failed write must not leave a partially filled slot that a retry
        # would report as a hit.
        try:
            for projection in _PROJECTIONS:
                for component in _COMPONENTS:
                    self.stacked[projection][component][slot] = tensors[projection][component]
        except BaseException:
            if slot not in self.free:
                self.free.append(slot)
            raise
        self.slots[expert] = slot
        if self.capacity != self.num_experts:
            self.slot_table[expert] = slot
        return slot

    def invalidate(self, expert: int) -> None:
        slot = self.slots.pop(expert, None)
        if slot is not None and slot not in self.free:
            self.free.append(slot)
        if self.capacity != self.num_experts:
            self.slot_table[expert] = -1

    def lease(self, slot: int) -> None:
        self.leased.add(slot)

    def release(self, slot: int) -> None:
        self.leased.discard(slot)


class ExpertCache:
    """Per-layer byte-bounded LRU of packed expert tensors."""

    def __init__(
        self,
        index: ExpertIndex,
        *,
        budget_bytes: int,
        num_layers: int,
        num_experts: int,
        staging_bytes: int | None = None,
    ) -> None:
        if budget_bytes <= 0:
            raise ExpertCacheError("expert cache budget must be positive")
        self.reader_backend = os.environ.get("MLX_ONE_EXPERT_READER", "python")
        self._native_read = None
        self._read_workers = 4
        if self.reader_backend == "native":
            from mlx_one.mlxboost.native.capabilities import load_extension

            try:
                self._native_read = load_extension().read_batch
            except (RuntimeError, ImportError, AttributeError) as exc:
                raise ExpertCacheError(f"native expert reader unavailable: {exc}") from exc
        elif self.reader_backend != "python":
            raise ExpertCacheError("MLX_ONE_EXPERT_READER must be python or native")
        self.index = index
        self.budget_bytes = budget_bytes
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.expert_bytes = index.expert_nbytes(0, 0)
        self.slots_per_layer = min(
            budget_bytes // (num_layers * self.expert_bytes), num_experts
        )
        if self.slots_per_layer < 1:
            raise ExpertCacheError(
                "expert cache budget is smaller than one expert per layer: "
                f"{budget_bytes} < {num_layers * self.expert_bytes}"
            )
        self.cache_bytes = self.slots_per_layer * self.expert_bytes * num_layers
        self.fully_resident = self.slots_per_layer == num_experts
        # The fast path is only safe after every slot has been filled.  A
        # capacity-only check would route a 100% run into zero-filled slots
        # when the budget loop creates the cache without prefetching.
        self.ready = False
        # The restricted-budget fallback holds the per-expert arrays and then
        # the stacked copy, so admission must cover both live sets.
        minimum_staging = 2 * num_experts * self.expert_bytes
        self.staging_bytes = (
            staging_bytes if staging_bytes is not None else minimum_staging
        )
        if self.staging_bytes < minimum_staging:
            raise ExpertCacheError(
                "expert staging budget is smaller than the fallback live set: "
                f"{self.staging_bytes} < {minimum_staging}"
            )
        shapes = {
            component: index.location(0, 0, "gate_proj", component).shape
            for component in _COMPONENTS
        }
        self.layers = [
            _LayerCache(self.slots_per_layer, shapes, num_experts)
            for _ in range(num_layers)
        ]
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.demand_bytes = 0
        self.hit_bytes = 0
        self.stall_seconds = 0.0

    def _read_expert(self, layer: int, expert: int) -> dict:
        if self._native_read is not None:
            return self._read_expert_native(layer, expert)
        return self._read_expert_python(layer, expert)

    def _read_expert_native(self, layer: int, expert: int) -> dict:
        locations = [
            (projection, component,
             self.index.location(layer, expert, projection, component))
            for projection in _PROJECTIONS
            for component in _COMPONENTS
        ]
        fds = [self.index.fd(loc.shard) for _, _, loc in locations]
        offsets = [loc.offset for _, _, loc in locations]
        nbytes = [loc.nbytes for _, _, loc in locations]
        buffers = self._native_read(fds, offsets, nbytes, self._read_workers)
        result = {projection: {} for projection in _PROJECTIONS}
        for (projection, component, loc), raw in zip(locations, buffers, strict=True):
            dtype = {"U32": np.uint32, "U8": np.uint8, "BF16": np.uint16}[loc.dtype]
            array = mx.array(np.frombuffer(raw, dtype=dtype).reshape(loc.shape))
            if component == "bias":
                array = array.view(mx.bfloat16)
            result[projection][component] = array
        return result

    def _read_expert_python(self, layer: int, expert: int) -> dict:
        result = {}
        for projection in _PROJECTIONS:
            weight = mx.array(self.index.read(layer, expert, projection, "weight"))
            scales = mx.array(self.index.read(layer, expert, projection, "scales"))
            bias = mx.array(self.index.read(layer, expert, projection, "bias")).view(
                mx.bfloat16
            )
            result[projection] = {"weight": weight, "scales": scales, "bias": bias}
        return result

    def get(self, layer: int, expert: int) -> int:
        layer_cache = self.layers[layer]
        slot = layer_cache.find(expert)
        if slot is not None:
            self.hits += 1
            self.hit_bytes += self.expert_bytes
            layer_cache.lease(slot)
            return slot
        self.misses += 1
        started = time.perf_counter()
        tensors = self._read_expert(layer, expert)
        self.stall_seconds += time.perf_counter() - started
        self.demand_bytes += self.expert_bytes
        slot = layer_cache.allocate(expert, tensors)
        layer_cache.lease(slot)
        return slot

    def read(self, layer: int, expert: int) -> dict:
        """Direct read for the restricted-budget prefill fallback."""
        self.misses += 1
        started = time.perf_counter()
        tensors = self._read_expert(layer, expert)
        self.stall_seconds += time.perf_counter() - started
        self.demand_bytes += self.expert_bytes
        return tensors

    def release(self, layer: int, slots) -> None:
        layer_cache = self.layers[layer]
        for slot in slots:
            layer_cache.release(slot)

    def invalidate(self, layer: int, experts) -> None:
        layer_cache = self.layers[layer]
        for expert in experts:
            layer_cache.invalidate(int(expert))

    def stacked(self, layer: int) -> dict:
        return self.layers[layer].stacked

    def slot_table(self, layer: int):
        return self.layers[layer].slot_table

    def prefetch_all(self) -> None:
        """Freeze the resident slot map by filling every slot once.

        Only valid when every expert fits.  The slot table is the identity, so
        the forward can gather it on the GPU and never read routing back.
        """
        if not self.fully_resident:
            raise ExpertCacheError("prefetch_all requires a fully resident cache")
        for layer in range(self.num_layers):
            layer_cache = self.layers[layer]
            for expert in range(self.num_experts):
                started = time.perf_counter()
                tensors = self._read_expert(layer, expert)
                self.stall_seconds += time.perf_counter() - started
                self.demand_bytes += self.expert_bytes
                self.misses += 1
                layer_cache.allocate(expert, tensors, slot=expert)
            mx.eval(
                [t for projection in layer_cache.stacked.values()
                 for t in projection.values()]
            )
        self.ready = True

    def ensure_ready(self) -> None:
        if self.fully_resident and not self.ready:
            self.prefetch_all()

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.demand_bytes = 0
        self.hit_bytes = 0
        self.stall_seconds = 0.0

    def stats(self) -> dict:
        total = self.hit_bytes + self.demand_bytes
        return {
            "budget_bytes": self.budget_bytes,
            "expert_bytes": self.expert_bytes,
            "slots_per_layer": self.slots_per_layer,
            "cache_bytes": self.cache_bytes,
            "staging_bytes": self.staging_bytes,
            "reader_backend": self.reader_backend,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "demand_bytes": self.demand_bytes,
            "hit_bytes": self.hit_bytes,
            "byte_weighted_hit_rate": self.hit_bytes / total if total else 0.0,
            "stall_seconds": self.stall_seconds,
        }


class StreamingExperts(nn.Module):
    """Drop-in replacement for ``SelectedExperts`` backed by ``ExpertCache``."""

    def __init__(
        self,
        inputs: int,
        hidden: int,
        experts: int,
        *,
        bias: bool = False,
        swiglu_limit: float | None = None,
        cache: ExpertCache,
        layer: int,
    ) -> None:
        super().__init__()
        self.inputs = inputs
        self.hidden = hidden
        self.num_experts = experts
        self.swiglu_limit = swiglu_limit
        self.cache = cache
        self.layer = layer

    def _linear(self, x, indices, tensors):
        y = mx.gather_qmm(
            x,
            tensors["weight"],
            tensors["scales"],
            None,
            rhs_indices=indices,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        return y + tensors["bias"][indices][..., None, :]

    def _activate(self, gate, up):
        if self.swiglu_limit is None:
            return nn.silu(gate) * up
        gate = mx.minimum(gate, self.swiglu_limit)
        up = mx.clip(up, -self.swiglu_limit, self.swiglu_limit)
        return (up + 1) * (gate * mx.sigmoid(1.702 * gate))

    def __call__(self, x, indices):
        x = mx.expand_dims(x, (-2, -3))
        if self.cache.ready:
            # Frozen slot map: gather expert -> slot on the GPU and keep the
            # stock gather_qmm.  No host readback, no lease, no explicit eval,
            # so the step stays lazy like the resident path.
            slot_indices = self.cache.slot_table(self.layer)[indices]
            stacked = self.cache.stacked(self.layer)
            gate = self._linear(x, slot_indices, stacked["gate_proj"])
            up = self._linear(x, slot_indices, stacked["up_proj"])
            return self._linear(
                self._activate(gate, up), slot_indices, stacked["down_proj"]
            ).squeeze(-2)
        unique = np.unique(np.array(indices))
        if len(unique) <= self.cache.slots_per_layer:
            slots = []
            try:
                for expert in unique:
                    slots.append(self.cache.get(self.layer, int(expert)))
                mapping = np.zeros(self.num_experts, dtype=np.int32)
                mapping[unique] = slots
                slot_indices = mx.array(mapping)[indices]
                stacked = self.cache.stacked(self.layer)
                gate = self._linear(x, slot_indices, stacked["gate_proj"])
                up = self._linear(x, slot_indices, stacked["up_proj"])
                out = self._linear(
                    self._activate(gate, up), slot_indices, stacked["down_proj"]
                ).squeeze(-2)
                mx.eval(out)
                return out
            except BaseException:
                # A failed fill or evaluation must not leave a partially
                # written slot that a retry would report as a hit.
                self.cache.invalidate(self.layer, unique)
                raise
            finally:
                self.cache.release(self.layer, slots)
        live_bytes = 2 * len(unique) * self.cache.expert_bytes
        if live_bytes > self.cache.staging_bytes:
            raise ExpertCacheError(
                "expert staging budget cannot hold the fallback live set: "
                f"{live_bytes} > {self.cache.staging_bytes}"
            )
        tensors = [self.cache.read(self.layer, int(expert)) for expert in unique]
        mapping = np.zeros(self.num_experts, dtype=np.int32)
        mapping[unique] = np.arange(len(unique), dtype=np.int32)
        slot_indices = mx.array(mapping)[indices]
        stacked = {
            projection: {
                component: mx.stack([t[projection][component] for t in tensors])
                for component in _COMPONENTS
            }
            for projection in _PROJECTIONS
        }
        gate = self._linear(x, slot_indices, stacked["gate_proj"])
        up = self._linear(x, slot_indices, stacked["up_proj"])
        out = self._linear(
            self._activate(gate, up), slot_indices, stacked["down_proj"]
        ).squeeze(-2)
        mx.eval(out)
        return out


def enable_expert_streaming(
    model,
    index: ExpertIndex,
    *,
    budget_bytes: int,
    staging_bytes: int | None = None,
) -> ExpertCache:
    """Replace every layer's resident experts with the streaming cache."""
    config = model.config
    cache = ExpertCache(
        index,
        budget_bytes=budget_bytes,
        num_layers=config.num_hidden_layers,
        num_experts=config.num_local_experts,
        staging_bytes=staging_bytes,
    )
    for layer_index, layer in enumerate(model.model.layers):
        old = layer.mlp.experts
        layer.mlp.experts = StreamingExperts(
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
            bias=True,
            swiglu_limit=config.swiglu_limit,
            cache=cache,
            layer=layer_index,
        )
        del old
    mx.clear_cache()
    cache.ensure_ready()
    return cache
