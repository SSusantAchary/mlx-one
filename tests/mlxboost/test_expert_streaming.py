"""Expert index, cache, and streaming parity fixtures."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

if os.environ.get("MLX_ONE_RUN_MLX_TESTS") != "1":
    pytest.skip("Requires opt-in Metal tests", allow_module_level=True)

import mlx.core as mx

from mlx_one.mlxboost.expert_cache import ExpertCache, ExpertCacheError, StreamingExperts
from mlx_one.mlxboost.expert_index import ExpertIndex, ExpertIndexError
from mlx_one.models.shared.sparse import SelectedExperts

CHECKPOINT = Path(os.environ.get(
    "MLX_ONE_GPTOSS_TEST_CHECKPOINT",
    str(Path.home() / "mlx-one-models" / "gpt-oss-20b-MXFP4-Q4"),
)).expanduser().resolve()
requires_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.exists(), reason="GPT-OSS MXFP4 checkpoint is not available"
)


@requires_checkpoint
def test_expert_index_reads_per_expert_slices():
    from safetensors import safe_open

    index = ExpertIndex(CHECKPOINT, num_layers=24, num_experts=32)
    try:
        with safe_open(
            str(CHECKPOINT / "model-00001-of-00003.safetensors"), framework="numpy"
        ) as handle:
            weight = handle.get_tensor("model.layers.0.mlp.experts.gate_proj.weight")
            scales = handle.get_tensor("model.layers.0.mlp.experts.gate_proj.scales")
        assert np.array_equal(weight[3], index.read(0, 3, "gate_proj", "weight"))
        assert np.array_equal(scales[3], index.read(0, 3, "gate_proj", "scales"))
        assert index.expert_nbytes(0, 0) == 13_236_480
    finally:
        index.close()


@requires_checkpoint
def test_expert_cache_stacked_matches_index():
    index = ExpertIndex(CHECKPOINT, num_layers=1, num_experts=32)
    try:
        cache = ExpertCache(
            index,
            budget_bytes=index.expert_nbytes(0, 0),
            num_layers=1,
            num_experts=32,
        )
        slot = cache.get(0, 5)
        stacked = cache.stacked(0)
        for projection in ("gate_proj", "up_proj", "down_proj"):
            for component in ("weight", "scales"):
                assert np.array_equal(
                    index.read(0, 5, projection, component),
                    np.array(stacked[projection][component][slot]),
                )
            expected = mx.array(index.read(0, 5, projection, "bias")).view(mx.bfloat16)
            assert bool(mx.all(expected == stacked[projection]["bias"][slot]).item())
        cache.release(0, [slot])
    finally:
        index.close()


def test_streaming_experts_match_selected_experts():
    mx.random.seed(0)
    inputs, hidden, experts = 64, 64, 4
    resident = SelectedExperts(inputs, hidden, experts, bias=True, swiglu_limit=7.0)
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(
            resident,
            name,
            getattr(resident, name).to_quantized(group_size=32, bits=4, mode="mxfp4"),
        )
    mx.eval(resident.parameters())

    class FakeCache:
        slots_per_layer = experts
        fully_resident = True
        ready = True

        def __init__(self, module):
            self.module = module
            self._slot_table = mx.arange(experts, dtype=mx.int32)
            self._stacked = {
                projection: {
                    "weight": getattr(module, projection).weight,
                    "scales": getattr(module, projection).scales,
                    "bias": getattr(module, projection).bias,
                }
                for projection in ("gate_proj", "up_proj", "down_proj")
            }

        def get(self, layer, expert):
            return expert

        def release(self, layer, slots):
            return None

        def stacked(self, layer):
            return self._stacked

        def slot_table(self, layer):
            return self._slot_table

    stream = StreamingExperts(
        inputs, hidden, experts, bias=True, swiglu_limit=7.0,
        cache=FakeCache(resident), layer=0,
    )
    x = mx.random.normal((1, 3, inputs))
    indices = mx.array([[[0, 1, 2, 3], [3, 2, 1, 0], [1, 1, 2, 2]]], dtype=mx.int32)
    expected = resident(x, indices)
    actual = stream(x, indices)
    mx.eval(expected, actual)
    assert bool(mx.all(expected == actual).item())


def test_lease_released_after_read_failure():
    class FailingCache:
        slots_per_layer = 4
        fully_resident = False
        ready = False
        expert_bytes = 1
        staging_bytes = 10**9

        def __init__(self):
            self.leased = set()
            self.calls = 0

        def get(self, layer, expert):
            self.calls += 1
            if self.calls == 2:
                raise OSError("injected read failure")
            self.leased.add(expert)
            return expert

        def release(self, layer, slots):
            for slot in slots:
                self.leased.discard(slot)

        def invalidate(self, layer, experts):
            return None

        def stacked(self, layer):
            return None

        def read(self, layer, expert):
            raise AssertionError("fallback should not run")

    cache = FailingCache()
    stream = StreamingExperts(
        64, 64, 4, bias=True, swiglu_limit=7.0, cache=cache, layer=0
    )
    x = mx.random.normal((1, 1, 64))
    indices = mx.array([[[0, 1, 2, 3]]], dtype=mx.int32)
    with pytest.raises(OSError):
        stream(x, indices)
    assert cache.leased == set()


def test_expert_index_rejects_truncated_shard(tmp_path):
    from safetensors.numpy import save_file

    path = tmp_path / "model-00001-of-00003.safetensors"
    save_file(
        {"model.layers.0.mlp.experts.gate_proj.weight":
         np.zeros((4, 64, 8), dtype=np.uint32)},
        str(path),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map": {"model.layers.0.mlp.experts.gate_proj.weight": '
        '"model-00001-of-00003.safetensors"}}'
    )
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.raises(ExpertIndexError):
        ExpertIndex(tmp_path, num_layers=1, num_experts=4)


def test_expert_index_rejects_duplicate_shard_tensor(tmp_path):
    from safetensors.numpy import save_file

    name = "model.layers.0.mlp.experts.gate_proj.weight"
    tensor = np.zeros((4, 64, 8), dtype=np.uint32)
    save_file({name: tensor}, str(tmp_path / "first.safetensors"))
    save_file({name: tensor}, str(tmp_path / "second.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "first.safetensors", "other": "second.safetensors"}
    }))
    with pytest.raises(ExpertIndexError, match="duplicate expert tensor"):
        ExpertIndex(tmp_path, num_layers=1, num_experts=4)


def test_expert_reader_defaults_to_python(monkeypatch):
    from mlx_one.mlxboost.native import capabilities

    index = SimpleNamespace(
        expert_nbytes=lambda *_: 1,
        location=lambda *_: SimpleNamespace(shape=(1,)),
    )
    monkeypatch.delenv("MLX_ONE_EXPERT_READER", raising=False)

    def unavailable():
        raise RuntimeError("extension unavailable")

    monkeypatch.setattr(capabilities, "load_extension", unavailable)
    cache = ExpertCache(index, budget_bytes=1, num_layers=1, num_experts=2)
    assert cache.stats()["reader_backend"] == "python"
    assert cache._native_read is None

    monkeypatch.setenv("MLX_ONE_EXPERT_READER", "native")
    with pytest.raises(ExpertCacheError, match="native expert reader unavailable"):
        ExpertCache(index, budget_bytes=1, num_layers=1, num_experts=2)


@requires_checkpoint
def test_failed_fill_is_not_a_hit(monkeypatch):
    index = ExpertIndex(CHECKPOINT, num_layers=1, num_experts=32)
    try:
        cache = ExpertCache(
            index,
            budget_bytes=index.expert_nbytes(0, 0),
            num_layers=1,
            num_experts=32,
        )
        real_read = cache._read_expert
        calls = {"n": 0}

        def bad_read(layer, expert):
            calls["n"] += 1
            tensors = real_read(layer, expert)
            if calls["n"] == 1:
                tensors["gate_proj"]["scales"] = mx.zeros((2, 2), dtype=mx.uint8)
            return tensors

        monkeypatch.setattr(cache, "_read_expert", bad_read)
        with pytest.raises(ValueError):
            cache.get(0, 0)
        assert cache.hits == 0
        assert 0 not in cache.layers[0].slots
        slot = cache.get(0, 0)
        assert cache.hits == 0
        assert cache.layers[0].slots[0] == slot
        cache.release(0, [slot])
    finally:
        index.close()


@requires_checkpoint
def test_expert_index_rejects_missing_layer():
    with pytest.raises(ExpertIndexError):
        ExpertIndex(
            CHECKPOINT, num_layers=25, num_experts=32,
            hidden_size=2880, intermediate_size=2880,
        )


@requires_checkpoint
def test_expert_index_rejects_wrong_bias_dtype():
    from dataclasses import replace

    index = ExpertIndex(
        CHECKPOINT, num_layers=1, num_experts=32,
        hidden_size=2880, intermediate_size=2880,
    )
    try:
        loc = index._locations[(0, 0, "gate_proj", "bias")]
        index._locations[(0, 0, "gate_proj", "bias")] = replace(loc, dtype="F16")
        with pytest.raises(ExpertIndexError):
            index._validate_contract()
    finally:
        index.close()


@requires_checkpoint
def test_streaming_memory_admission(monkeypatch):
    from mlx_one.text.loading import (
        TextModelLoadError,
        _check_checkpoint_memory,
        _check_streaming_memory,
    )

    index = ExpertIndex(
        CHECKPOINT, num_layers=24, num_experts=32,
        hidden_size=2880, intermediate_size=2880,
    )
    config = SimpleNamespace(num_hidden_layers=24, num_local_experts=32)
    try:
        # 6 GiB fits the streamed plan but is below the 11.18 GB resident
        # checkpoint, so the streamed check passes and the resident check fails.
        monkeypatch.setattr(mx, "device_info", lambda: {
            "max_recommended_working_set_size": 6 * 1024**3})
        monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
        _check_streaming_memory(CHECKPOINT, index, 2541404160, config)
        with pytest.raises(TextModelLoadError):
            _check_checkpoint_memory(CHECKPOINT)
        # 4 GiB is below the streamed plan, so admission rejects before any
        # slot allocation.
        monkeypatch.setattr(mx, "device_info", lambda: {
            "max_recommended_working_set_size": 4 * 1024**3})
        with pytest.raises(TextModelLoadError):
            _check_streaming_memory(CHECKPOINT, index, 2541404160, config)
    finally:
        index.close()


@requires_checkpoint
def test_loader_uses_only_streaming_admission(monkeypatch):
    from mlx_one.text import loading

    class TensorReadReached(Exception):
        pass

    def read_tensors(root, *, skip_experts):
        assert root == CHECKPOINT
        assert skip_experts
        raise TensorReadReached()

    monkeypatch.setattr(loading, "_read_safetensors", read_tensors)
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": 6 * 1024**3
    })
    # Keep allocation light while preserving the call order of the real loader.
    from mlx_one.mlxboost import expert_cache

    monkeypatch.setattr(expert_cache, "ExpertCache", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    with pytest.raises(TensorReadReached):
        loading.load_text_model(
            CHECKPOINT, offline=True, expert_streaming_budget_bytes=2_541_404_160
        )
