"""Check seeded compatibility against the original sampler, including CDF edges."""

import math
import random

import numpy as np
import pytest

from mlx_one.text.sampling import _sample_probabilities
from mlx_one.text.schemas import TextGenerationOptions


def original(probabilities, options, rng):
    ranked = sorted(enumerate(probabilities.tolist()), key=lambda item: item[1], reverse=True)
    if options.top_k is not None:
        ranked = ranked[: options.top_k]
    if options.top_p < 1:
        cutoff = options.top_p * sum(p for _, p in ranked)
        selected, cumulative = [], 0.0
        for item in ranked:
            selected.append(item)
            cumulative += item[1]
            if cumulative >= cutoff:
                break
        ranked = selected
    total = sum(p for _, p in ranked)
    if not math.isfinite(total) or total <= 0:
        raise RuntimeError("sampling probabilities are invalid")
    threshold, cumulative = rng.random() * total, 0.0
    for token, probability in ranked:
        cumulative += probability
        if threshold <= cumulative:
            return token
    return ranked[-1][0]


@pytest.mark.parametrize("top_k", [None, 1, 7, 500])
@pytest.mark.parametrize("top_p", [1.0, 0.9, 0.01])
def test_seeded_sequence_and_rng_state_match_original(top_k, top_p):
    options = TextGenerationOptions(temperature=0.7, top_k=top_k, top_p=top_p)
    # Include exact ties, zeros, and a large dynamic range.
    values = np.random.default_rng(17).lognormal(0, 7, 257).astype(np.float32)
    values[:10] = 0
    values[10:20] = values[20]
    values /= values.sum()
    before, after = random.Random(42), random.Random(42)
    for _ in range(50):
        assert _sample_probabilities(values, options, after) == original(values, options, before)
    assert before.getstate() == after.getstate()


@pytest.mark.parametrize("top_k,top_p", [(None, 1), (None, 0.9), (40, 0.9)])
def test_gptoss_vocabulary_matches_original(top_k, top_p):
    values = np.random.default_rng(19).random(201088).astype(np.float32)
    values /= values.sum()
    options = TextGenerationOptions(temperature=0.7, top_k=top_k, top_p=top_p)
    for seed in range(3):
        assert _sample_probabilities(values, options, random.Random(seed)) == original(
            values, options, random.Random(seed)
        )


class FixedRandom:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


@pytest.mark.parametrize("threshold", [0, 0.25, np.nextafter(0.25, 1), 0.5, 0.75, 1])
@pytest.mark.parametrize("top_p", [0.5, 1.0])
def test_ties_cdf_boundaries_and_terminal_fallback(threshold, top_p):
    options = TextGenerationOptions(temperature=1, top_p=top_p)
    values = np.array([0.25] * 4 + [0.0], dtype=np.float32)
    assert _sample_probabilities(values, options, FixedRandom(threshold)) == original(
        values, options, FixedRandom(threshold)
    )


@pytest.mark.parametrize("values", [[0, 0], [float("nan"), 1], [float("inf"), 1]])
def test_invalid_probability_mass_is_rejected(values):
    with pytest.raises(RuntimeError, match="sampling probabilities are invalid"):
        _sample_probabilities(
            np.array(values), TextGenerationOptions(temperature=1), random.Random()
        )


@pytest.mark.parametrize("top_p", [1.0, 0.9, 0.01])
def test_bf16_integer_ranking_preserves_ties_signed_zero_and_seed(top_p):
    values = np.random.default_rng(23).random(201088).astype(np.float32)
    values /= values.sum()
    # Exactly representable BF16 values, exported to float32 as in select_token.
    values.view(np.uint32)[:] &= np.uint32(0xFFFF0000)
    values[:4] = [0.0, -0.0, 0.0, -0.0]
    options = TextGenerationOptions(temperature=0.7, top_p=top_p)
    for seed in range(4):
        assert _sample_probabilities(values, options, random.Random(seed)) == original(
            values, options, random.Random(seed)
        )


def _native_sampler():
    try:
        from mlx_one.mlxboost.native import _extension_or_none
    except ImportError:  # pragma: no cover - package always ships
        pytest.skip("native extension package unavailable")
    module = _extension_or_none()
    if module is None:
        pytest.skip("native sampler unavailable on this host")
    return module


def native_sample(module, probabilities, options, rng):
    import sys

    import mlx.core as mx

    draw = rng.random()
    return int(
        module.sample_top_k_top_p(
            mx.array(probabilities, dtype=mx.float32),
            options.top_k or 0,
            options.top_p,
            draw,
            sys.version_info >= (3, 12),
        )
    )


@pytest.mark.parametrize("top_k", [None, 1, 7, 500])
@pytest.mark.parametrize("top_p", [1.0, 0.9, 0.01])
def test_native_sampler_matches_reference_and_rng_state(top_k, top_p):
    module = _native_sampler()
    options = TextGenerationOptions(temperature=0.7, top_k=top_k, top_p=top_p)
    values = np.random.default_rng(17).lognormal(0, 7, 257).astype(np.float32)
    values[:10] = 0
    values[10:20] = values[20]
    values /= values.sum()
    before, after = random.Random(42), random.Random(42)
    for _ in range(50):
        assert native_sample(module, values, options, after) == _sample_probabilities(
            values, options, before
        )
    assert before.getstate() == after.getstate()


@pytest.mark.parametrize("top_k,top_p", [(None, 1), (None, 0.9), (40, 0.9)])
def test_native_sampler_gptoss_vocabulary_matches_reference(top_k, top_p):
    module = _native_sampler()
    values = np.random.default_rng(19).random(201088).astype(np.float32)
    values /= values.sum()
    options = TextGenerationOptions(temperature=0.7, top_k=top_k, top_p=top_p)
    for seed in range(3):
        assert native_sample(module, values, options, random.Random(seed)) == _sample_probabilities(
            values, options, random.Random(seed)
        )


@pytest.mark.parametrize("top_p", [1.0, 0.9, 0.01])
def test_native_sampler_bf16_ranking_preserves_ties_and_signed_zero(top_p):
    module = _native_sampler()
    values = np.random.default_rng(23).random(201088).astype(np.float32)
    values /= values.sum()
    values.view(np.uint32)[:] &= np.uint32(0xFFFF0000)
    values[:4] = [0.0, -0.0, 0.0, -0.0]
    options = TextGenerationOptions(temperature=0.7, top_p=top_p)
    for seed in range(4):
        assert native_sample(module, values, options, random.Random(seed)) == _sample_probabilities(
            values, options, random.Random(seed)
        )


@pytest.mark.parametrize("threshold", [0, 0.25, np.nextafter(0.25, 1), 0.5, 0.75, 1])
@pytest.mark.parametrize("top_p", [0.5, 1.0])
def test_native_sampler_cdf_boundaries(threshold, top_p):
    module = _native_sampler()
    options = TextGenerationOptions(temperature=1, top_p=top_p)
    values = np.array([0.25] * 4 + [0.0], dtype=np.float32)
    assert native_sample(module, values, options, FixedRandom(threshold)) == _sample_probabilities(
        values, options, FixedRandom(threshold)
    )


@pytest.mark.parametrize("values", [[0, 0], [float("nan"), 1], [float("inf"), 1]])
def test_native_sampler_rejects_invalid_probability_mass(values):
    module = _native_sampler()
    with pytest.raises(RuntimeError, match="sampling probabilities are invalid"):
        native_sample(
            module,
            np.array(values, dtype=np.float32),
            TextGenerationOptions(temperature=1),
            random.Random(),
        )


def test_select_token_opt_in_matches_reference(monkeypatch):
    import mlx.core as mx

    from mlx_one.text.sampling import select_token

    _native_sampler()
    mx.random.seed(3)
    logits = mx.random.normal((201088,)).astype(mx.float32)
    options = TextGenerationOptions(temperature=0.7, top_k=40, top_p=0.9, seed=0)
    monkeypatch.setenv("MLX_ONE_NATIVE_SAMPLER", "1")
    native = [select_token(logits, options, random.Random(seed)) for seed in range(5)]
    monkeypatch.setenv("MLX_ONE_NATIVE_SAMPLER", "0")
    reference = [select_token(logits, options, random.Random(seed)) for seed in range(5)]
    assert native == reference


def _sequential_sum(values):
    total = 0.0
    for value in values:
        total += value
    return total


def _original_sequential(probabilities, options, rng):
    ranked = sorted(enumerate(probabilities.tolist()), key=lambda item: item[1], reverse=True)
    if options.top_k is not None:
        ranked = ranked[: options.top_k]
    if options.top_p < 1:
        cutoff = options.top_p * _sequential_sum([p for _, p in ranked])
        selected, cumulative = [], 0.0
        for item in ranked:
            selected.append(item)
            cumulative += item[1]
            if cumulative >= cutoff:
                break
        ranked = selected
    total = _sequential_sum([p for _, p in ranked])
    if not math.isfinite(total) or total <= 0:
        raise RuntimeError("sampling probabilities are invalid")
    threshold, cumulative = rng.random() * total, 0.0
    for token, probability in ranked:
        cumulative += probability
        if threshold <= cumulative:
            return token
    return ranked[-1][0]


@pytest.mark.parametrize("top_k", [None, 7, 500])
@pytest.mark.parametrize("top_p", [1.0, 0.9, 0.01])
def test_native_sampler_sequential_sum_matches_python_310(top_k, top_p):
    import mlx.core as mx

    module = _native_sampler()
    options = TextGenerationOptions(temperature=0.7, top_k=top_k, top_p=top_p)
    values = np.random.default_rng(31).lognormal(0, 7, 257).astype(np.float32)
    values[:10] = 0
    values[10:20] = values[20]
    values /= values.sum()
    array = mx.array(values, dtype=mx.float32)
    for seed in range(20):
        expected = _original_sequential(values, options, random.Random(seed))
        actual = int(
            module.sample_top_k_top_p(
                array, top_k or 0, top_p, random.Random(seed).random(), False
            )
        )
        assert actual == expected


def test_native_sampler_matches_actual_mlx_bf16_softmax():
    import mlx.core as mx

    module = _native_sampler()
    mx.random.seed(7)
    logits = mx.random.normal((201088,)).astype(mx.bfloat16)
    probabilities = mx.softmax(logits, axis=-1).astype(mx.float32)
    mx.eval(probabilities)
    values = np.asarray(probabilities)
    assert np.all((values.view(np.uint32) & 0xFFFF) == 0)
    for top_k, top_p in ((None, 1.0), (None, 0.9), (40, 0.9)):
        options = TextGenerationOptions(temperature=0.7, top_k=top_k, top_p=top_p)
        for seed in range(5):
            assert native_sample(
                module, values, options, random.Random(seed)
            ) == _sample_probabilities(values, options, random.Random(seed))


def test_select_token_clamps_huge_top_k(monkeypatch):
    import mlx.core as mx

    from mlx_one.text.sampling import select_token

    _native_sampler()
    mx.random.seed(5)
    logits = mx.random.normal((257,)).astype(mx.float32)
    options = TextGenerationOptions(temperature=0.7, top_k=2**31, top_p=1.0)
    monkeypatch.setenv("MLX_ONE_NATIVE_SAMPLER", "1")
    native = [select_token(logits, options, random.Random(seed)) for seed in range(5)]
    monkeypatch.setenv("MLX_ONE_NATIVE_SAMPLER", "0")
    reference = [select_token(logits, options, random.Random(seed)) for seed in range(5)]
    assert native == reference
