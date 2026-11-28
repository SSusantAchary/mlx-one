"""Opt-in tiny-MLX tests for native Sentence Transformers encoders."""

from __future__ import annotations

import os

import pytest

if os.environ.get("MLX_ONE_RUN_MLX_TESTS") != "1":
    pytest.skip("set MLX_ONE_RUN_MLX_TESTS=1 on a Metal host", allow_module_level=True)

import mlx.core as mx

from mlx_one.models.embeddings.bert.config import BertEmbeddingConfig
from mlx_one.models.embeddings.bert.model import BertForSentenceEmbedding
from mlx_one.models.embeddings.mpnet.config import (
    MPNetEmbeddingConfig,
    mpnet_relative_position_bucket,
)
from mlx_one.models.embeddings.mpnet.model import (
    MPNetForSentenceEmbedding,
    create_position_ids_from_input_ids,
    relative_position_bucket,
)
from mlx_one.models.shared import metal_reductions
from mlx_one.models.shared.encoder import masked_mean_pool


def bert_config(**updates: object) -> BertEmbeddingConfig:
    values = {
        "vocab_size": 32,
        "hidden_size": 12,
        "num_hidden_layers": 2,
        "num_attention_heads": 3,
        "intermediate_size": 24,
        "max_position_embeddings": 16,
        "type_vocab_size": 2,
        "sentence_max_length": 8,
        "hidden_dropout_prob": 0.0,
        "attention_probs_dropout_prob": 0.0,
    }
    values.update(updates)
    return BertEmbeddingConfig.from_dict(values)


def mpnet_config(**updates: object) -> MPNetEmbeddingConfig:
    values = {
        "vocab_size": 32,
        "hidden_size": 12,
        "num_hidden_layers": 2,
        "num_attention_heads": 3,
        "intermediate_size": 24,
        "max_position_embeddings": 18,
        "relative_attention_num_buckets": 8,
        "relative_attention_max_distance": 16,
        "sentence_max_length": 8,
        "hidden_dropout_prob": 0.0,
        "attention_probs_dropout_prob": 0.0,
    }
    values.update(updates)
    return MPNetEmbeddingConfig.from_dict(values)


@pytest.mark.parametrize("dtype", [mx.bool_, mx.int32])
def test_metal_mean_pool_strides_weights_and_all_padding(monkeypatch, dtype):
    hidden = mx.random.normal((2, 7, 258), key=mx.random.key(43))[..., ::2]
    mask = mx.array([
        [0, 0, 1, 0, 0, 0, 2, 0, 3, 0, 0, 0, 1, 0],
        [0] * 14,
    ], dtype=dtype)[:, ::2]
    flag = "MLX_ONE_METAL_EMBEDDING_POOL"
    monkeypatch.delenv(flag, raising=False)
    expected = masked_mean_pool(hidden, mask, normalize=True)
    monkeypatch.setenv(flag, "1")
    actual = metal_reductions.try_embedding_mean_l2(hidden, mask)
    assert actual is not None
    assert mx.allclose(actual, expected, atol=2e-7, rtol=4e-6).item()
    assert mx.array_equal(actual[1], mx.zeros((129,))).item()
    assert metal_reductions.try_embedding_mean_l2(hidden.astype(mx.bfloat16), mask) is None


@pytest.mark.parametrize("factory,config", [
    (BertForSentenceEmbedding, bert_config),
    (MPNetForSentenceEmbedding, mpnet_config),
])
def test_encoder_uses_metal_mean_pool_when_enabled(monkeypatch, factory, config):
    model = factory(config(hidden_size=128, num_attention_heads=4, intermediate_size=256))
    model.eval()
    ids = mx.array([[3, 4, 0, 0], [5, 6, 7, 0]])
    mask = mx.array([[True, True, False, False], [True, True, True, False]])
    flag = "MLX_ONE_METAL_EMBEDDING_POOL"
    monkeypatch.delenv(flag, raising=False)
    expected = model(ids, attention_mask=mask).embeddings
    kernel = metal_reductions._embedding_mean_l2_kernel()
    launches = []

    def observe(**kwargs):
        launches.append(kwargs["grid"])
        return kernel(**kwargs)

    monkeypatch.setattr(metal_reductions, "_embedding_mean_l2_kernel", lambda: observe)
    monkeypatch.setenv(flag, "1")
    actual = model(ids, attention_mask=mask).embeddings
    assert launches == [(128, 4, 2)]
    assert mx.allclose(actual, expected, atol=2e-7, rtol=4e-6).item()


def test_long_single_sequence_uses_reference_pool(monkeypatch):
    monkeypatch.setenv("MLX_ONE_METAL_EMBEDDING_POOL", "1")
    hidden = mx.ones((1, 128, 384))
    mask = mx.ones((1, 128), dtype=mx.bool_)
    assert metal_reductions.try_embedding_mean_l2(hidden, mask) is None


def test_bert_shapes_hidden_states_pooling_normalization_and_similarity() -> None:
    model = BertForSentenceEmbedding(bert_config())
    tokens = mx.array([[1, 2, 3, 0], [4, 5, 0, 0]])
    mask = mx.array([[True, True, True, False], [True, True, False, False]])
    output = model(tokens, attention_mask=mask, output_hidden_states=True)
    similarity = model.similarity(output.embeddings, output.embeddings)
    mx.eval(output.embeddings, output.last_hidden_state, output.pooler_output, similarity)
    assert output.embeddings.shape == (2, 12)
    assert output.last_hidden_state.shape == (2, 4, 12)
    assert output.pooler_output.shape == (2, 12)
    assert len(output.hidden_states) == 3
    assert mx.max(mx.abs(mx.sum(output.embeddings**2, axis=-1) - 1)).item() < 1e-5
    assert similarity.shape == (2, 2)
    assert mx.max(mx.abs(mx.diag(similarity) - 1)).item() < 1e-5


def test_bert_masked_padding_is_invariant_and_token_types_are_active() -> None:
    model = BertForSentenceEmbedding(bert_config())
    mask = mx.array([[True, True, False, False], [True, True, False, False]])
    tokens = mx.array([[1, 2, 3, 4], [1, 2, 7, 8]])
    output = model(tokens, attention_mask=mask)
    typed = model(tokens[:1], attention_mask=mask[:1], token_type_ids=mx.ones((1, 4), mx.int32))
    mx.eval(output.embeddings, typed.embeddings)
    assert mx.max(mx.abs(output.embeddings[0] - output.embeddings[1])).item() < 1e-5
    assert mx.max(mx.abs(output.embeddings[0] - typed.embeddings[0])).item() > 1e-6


def test_mpnet_shapes_positions_relative_bias_and_similarity() -> None:
    model = MPNetForSentenceEmbedding(mpnet_config())
    tokens = mx.array([[2, 3, 4, 1], [5, 6, 1, 1]])
    output = model(tokens, output_hidden_states=True)
    positions = create_position_ids_from_input_ids(mx.array([[0, 5, 6, 1, 7]]), 1)
    scalar_positions = list(range(-20, 21))
    vector_buckets = relative_position_bucket(
        mx.array(scalar_positions), num_buckets=8, max_distance=16
    )
    expected = mx.array(
        [
            mpnet_relative_position_bucket(value, num_buckets=8, max_distance=16)
            for value in scalar_positions
        ]
    )
    similarity = model.similarity(output.embeddings, output.embeddings)
    mx.eval(output.embeddings, output.last_hidden_state, positions, vector_buckets, similarity)
    assert output.embeddings.shape == (2, 12)
    assert output.last_hidden_state.shape == (2, 4, 12)
    assert output.pooler_output.shape == (2, 12)
    assert len(output.hidden_states) == 3
    assert positions.tolist() == [[2, 3, 4, 1, 5]]
    assert mx.array_equal(vector_buckets, expected).item()
    assert model.encoder.compute_position_bias(4).shape == (1, 3, 4, 4)
    assert mx.max(mx.abs(mx.diag(similarity) - 1)).item() < 1e-5


def test_mpnet_masked_padding_is_invariant_and_all_padding_is_finite_zero() -> None:
    model = MPNetForSentenceEmbedding(mpnet_config())
    mask = mx.array([[True, True, False, False], [True, True, False, False]])
    tokens = mx.array([[2, 3, 4, 5], [2, 3, 7, 8]])
    output = model(tokens, attention_mask=mask)
    empty = model(mx.array([[1, 1, 1]]))
    mx.eval(output.embeddings, empty.embeddings)
    assert mx.max(mx.abs(output.embeddings[0] - output.embeddings[1])).item() < 1e-5
    assert mx.all(mx.isfinite(empty.embeddings)).item()
    assert mx.max(mx.abs(empty.embeddings)).item() == 0


def test_raw_masked_mean_pool_and_unnormalized_configuration() -> None:
    hidden = mx.array([[[1.0, 3.0], [3.0, 5.0], [100.0, 100.0]]])
    mask = mx.array([[True, True, False]])
    pooled = masked_mean_pool(hidden, mask)
    model = MPNetForSentenceEmbedding(
        mpnet_config(normalize_embeddings=False, add_pooling_layer=False)
    )
    output = model(mx.array([[2, 3, 1]]))
    mx.eval(pooled, output.embeddings)
    assert pooled.tolist() == [[2.0, 4.0]]
    assert output.pooler_output is None
    assert mx.abs(mx.sum(output.embeddings**2) - 1).item() > 1e-4


@pytest.mark.parametrize(
    ("model", "tokens"),
    [
        (BertForSentenceEmbedding(bert_config(sentence_max_length=3)), mx.array([[1, 2, 3, 4]])),
        (MPNetForSentenceEmbedding(mpnet_config(sentence_max_length=3)), mx.array([[2, 3, 4, 5]])),
    ],
)
def test_sentence_length_profiles_are_enforced(model: object, tokens: object) -> None:
    with pytest.raises(ValueError, match="sentence_max_length"):
        model(tokens)
