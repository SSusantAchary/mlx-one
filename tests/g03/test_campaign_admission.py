"""Warm and cold measurements must share exact context/memory boundaries."""

import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[2] / "benchmarks/g03/admission.py"
_spec = importlib.util.spec_from_file_location("g03_campaign_admission", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
admit = _module.admit


def test_full_logits_budget_and_model_limit_boundaries():
    budget = 8 * 1024**3
    resident = budget - 128 * 150000 * 4
    assert admit(128, 144, 150000, resident)["admitted"]
    assert admit(128, 143, 150000, resident)["reason"] == "model_context_limit"
    assert admit(128, 144, 150000, resident + 1)["reason"] == "8GiB_working_budget"
    result = admit(32768, 65536, 150000, 1024**3)
    assert result["context"] == 32768 and not result["admitted"]
    assert result["minimum_estimated_bytes"] == 32768 * 150000 * 4 + 1024**3


@pytest.mark.parametrize("context", [0, -1])
def test_invalid_context_rejected(context):
    with pytest.raises(ValueError):
        admit(context, 32768, 1000, 0)
