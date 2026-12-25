"""Diagnostic observers must preserve true inputs and token axes."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks/upstream"))
    return importlib.import_module("reference_repro"), importlib.import_module("contracts")


def test_observer_records_call_input_before_reassignment_and_4d_token_axis(modules):
    repro, _ = modules

    class Leaf:
        def __call__(self, x):
            x = x + 1
            return x

    class Model:
        def __init__(self):
            self.leaf = Leaf()

        def named_modules(self):
            return [("leaf", self.leaf)]

    model = Model()
    original = np.zeros((1, 2, 3, 4))
    with repro.trace(model, SimpleNamespace(array=np.ndarray)) as events:
        model.leaf(original)
    assert [name for name, _, _ in events] == ["leaf.input", "leaf.return"]
    assert events[0][1] is original
    assert np.all(events[0][1] == 0) and np.all(events[1][1] == 1)
    assert all(axis == 2 for _, _, axis in events)
    assert repro.last(original, events[0][2]).shape == (1, 2, 1, 4)


@pytest.mark.parametrize("m", [1, 2, 8])
def test_verifier_rejects_unsupported_rows_before_native_execution(modules, m):
    _, contracts = modules
    assert not contracts.verifier_supported(m, 896, 896, 4, 64, "float16")


def test_tail_group_and_format_guards(modules):
    _, contracts = modules
    assert contracts.verifier_supported(4, 896, 896, 4, 128, "bfloat16")
    assert not contracts.verifier_supported(4, 896, 129, 4, 128, "bfloat16")
    assert not contracts.verifier_supported(4, 896, 896, 6, 128, "bfloat16")
    assert not contracts.omlx_supported(4, 896, 896, 4, 32, "float16", 0)
    assert not contracts.omlx_supported(4, 896, 129, 4, 64, "float16", 0)
