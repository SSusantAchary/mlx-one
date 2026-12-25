"""Tiny native LFM3 target, patch packing and speculative rollback checks."""

import os
from types import SimpleNamespace

import pytest

from mlx_one.core.registry import get_registration
from mlx_one.models.language.lfm3.config import Lfm3Config
from mlx_one.models.language.lfm3.weights import weight_contract
from mlx_one.models.vision_language.lfm3_vl.config import Lfm3VLConfig
from mlx_one.models.vision_language.lfm3_vl.weights import weight_contract as vl_contract


def text_config():
    return dict(
        model_type="lfm3",
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        conv_L_cache=3,
        layer_types=["conv", "full_attention", "sliding_attention"],
        sliding_window=3,
        rope_parameters={
            "full_attention": {"rope_theta": 1000000, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_theta": 10000},
        },
    )


def vision_config():
    return Lfm3VLConfig.from_dict(
        dict(
            model_type="lfm3_vl",
            text_config=text_config(),
            image_token_id=55,
            vision_start_token_id=54,
            vision_end_token_id=56,
            projector_hidden_size=64,
            vision_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                patch_size=2,
                layer_types=["conv", "full_attention"],
                rope_parameters={"rope_type": "axial", "rope_theta": 1000000},
            ),
        )
    )


def test_registrations_and_config():
    assert get_registration("lfm3").config_class() is Lfm3Config
    assert get_registration("lfm3_vl").config_class() is Lfm3VLConfig
    config = Lfm3Config.from_dict(text_config())
    assert config.adjusted_intermediate_size == 64
    assert config.full_attn_idxs == (1, 2)
    assert config.model_type == "lfm3"
    assert config.rope_parameters["full_attention"]["partial_rotary_factor"] == 0.5
    with pytest.raises(ValueError, match="rotary"):
        Lfm3Config.from_dict({**text_config(), "rope_parameters": {}})


metal = pytest.mark.skipif(os.getenv("MLX_ONE_RUN_MLX_TESTS") != "1", reason="needs MLX")


@metal
def test_chunked_hybrid_attention_and_taps():
    import mlx.core as mx
    from mlx.utils import tree_flatten

    config = Lfm3Config.from_dict(text_config())
    model = get_registration("lfm3").model_class()(config)
    weight_contract(config).validate(dict(tree_flatten(model.parameters())))
    ids = mx.array([[1, 2, 3, 4, 5, 6, 7]])
    full = model(ids, output_hidden_states=True)
    cache = model.make_cache()
    first = model(ids[:, :4], cache=cache, taps=(0, 1))
    last = model(ids[:, 4:], cache=cache)
    assert all(c.offset == 7 for c in cache)
    assert mx.allclose(first.hidden_states[1], full.hidden_states[2][:, :4], atol=1e-4).item()
    assert mx.allclose(last.logits, full.logits[:, 4:], atol=1e-4).item()


@metal
def test_lfm3_vl_static_grid_and_placeholder_count():
    import mlx.core as mx
    from mlx.utils import tree_flatten

    config = vision_config()
    model = get_registration("lfm3_vl").model_class()(config)
    vl_contract(config).validate(dict(tree_flatten(model.parameters())))
    pixels = mx.ones((8, 24))
    media = dict(pixel_values=pixels, image_grid_thw=((1, 2, 4),))
    out = model(mx.array([[54, 55, 55, 56]]), **media)
    assert out.logits.shape == (1, 4, 64)
    assert mx.all(mx.isfinite(out.logits)).item()
    with pytest.raises(ValueError, match="placeholder"):
        model(mx.array([[54, 55, 56]]), **media)


@metal
def test_draft_state_only_appends_verified_context():
    import mlx.core as mx

    from mlx_one.core.cache import KVCache
    from mlx_one.models.language.lfm3.dspark import DSpark

    model = get_registration("lfm3").model_class()(Lfm3Config.from_dict(text_config()))
    draft = DSpark(
        dim=32, ff=64, heads=4, kv_heads=2, vocab=64, rank=8, layers=2, taps=(0, 1), mask_id=63
    )
    cache = [KVCache() for _ in draft.layers]
    for size in (3, 2):
        out = model(mx.ones((1, size), dtype=mx.int32), taps=(0, 1))
        candidates = draft.propose(model.model.embed_tokens, out.hidden_states, 2, cache, 4)
        mx.eval(candidates)
        assert candidates.shape == (1, 4)
    assert [c.offset for c in cache] == [5, 5]


@metal
@pytest.mark.parametrize("keep", [0, 1, 3, 4])
def test_hybrid_rollback_and_correction(keep):
    import mlx.core as mx

    from mlx_one.models.language.lfm3.dspark import _verification_cache

    model = get_registration("lfm3").model_class()(Lfm3Config.from_dict(text_config()))
    cache = _verification_cache(model)
    model(mx.array([[1, 2, 3]]), cache=cache)
    panel = [4, 5, 6, 7, 8]
    checked = model(mx.array([panel]), cache=cache)
    mx.eval(checked.logits)
    for entry in cache:
        assert entry.trim(4 - keep)
        assert entry.offset == 4 + keep
    actual = model(mx.array([[11]]), cache=cache).logits
    expected = model(mx.array([[1, 2, 3] + panel[: keep + 1] + [11]])).logits
    assert mx.allclose(actual[0, -1], expected[0, -1], atol=1e-4).item()


@metal
def test_draft_rejection_and_limits():
    import mlx.core as mx

    from mlx_one.models.language.lfm3.dspark import generate_dspark

    mx.random.seed(9)
    model = get_registration("lfm3").model_class()(Lfm3Config.from_dict(text_config()))
    tokenizer = SimpleNamespace(encode=lambda _: [1, 2, 3], decode=lambda ids: str(ids))
    bundle = SimpleNamespace(
        architecture="lfm3", model=model, tokenizer=tokenizer, eos_token_ids=(), context_length=64
    )
    draft = SimpleNamespace(
        target_architecture="lfm3",
        taps=(0, 1),
        layers=(),
        propose=lambda *args: mx.full((1, args[-1]), 7),
    )
    baseline = generate_dspark(bundle, "test", max_tokens=14)
    result = generate_dspark(bundle, "test", draft, max_tokens=14)
    assert result.token_ids == baseline.token_ids
    assert result.drafted > result.accepted and result.rounds > 0
    assert len(result.token_ids) == 14
    bundle.eos_token_ids = (baseline.token_ids[1],)
    assert generate_dspark(bundle, "test", draft, max_tokens=14).token_ids == baseline.token_ids[:1]
    draft.target_architecture = "lfm3_vl"
    with pytest.raises(ValueError, match="sidecar"):
        generate_dspark(bundle, "test", draft)


def test_cli_speculation_rejects_incompatible_flags(tmp_path):
    from click.testing import CliRunner

    from mlx_one.cli import main

    args = ["dspark", "target", "test"]
    result = CliRunner().invoke(main, [*args, "--plain", "--drafter", str(tmp_path)])
    assert result.exit_code == 2 and "--plain" in result.output
    result = CliRunner().invoke(main, [*args, "--draft-tokens", "9"])
    assert result.exit_code == 2 and "--draft-tokens" in result.output


@metal
def test_wrong_dspark_weights_rejected_before_loading(tmp_path):
    from mlx_one.models.language.lfm3.dspark import load_dspark

    config = SimpleNamespace(hidden_size=2048, vocab_size=128000, num_hidden_layers=24)
    bundle = SimpleNamespace(architecture="lfm3_vl", model=SimpleNamespace(config=config))
    (tmp_path / "model.safetensors").write_bytes(b"wrong family")
    with pytest.raises(ValueError, match="VL-2B-DSpark"):
        load_dspark(bundle, tmp_path, offline=True)


@metal
def test_static_image_processor_grid():
    from PIL import Image

    from mlx_one.models.vision_language.lfm3_vl.model import Lfm3Processor

    processor = Lfm3Processor(
        SimpleNamespace(encode=lambda x: [1] if x else []),
        vision_config(),
        min_pixels=64,
        max_pixels=256,
    )
    source = Image.new("RGB", (8, 8), "red")
    item = processor.prepare("<|vision_start|><|image|><|vision_end|>Test", [source])
    assert item.input_ids.tolist() == [[54, 55, 55, 55, 55, 56, 1]]
    assert item.pixel_values.shape == (16, 24)
    # Static RGB tiles repeat each color channel along the temporal dimension.
    assert item.pixel_values[0].tolist() == [1.0] * 8 + [-1.0] * 16
    with pytest.raises(ValueError, match="placeholders"):
        processor.prepare("Test", [source])


@metal
@pytest.mark.parametrize("family", ["1.7B", "VL-2B"])
def test_publisher_pair_offline(family):
    """Real pinned-asset smoke. Only runs when the four local directories are supplied."""
    from pathlib import Path

    from mlx_one.models.language.lfm3.dspark import generate_dspark, load_dspark
    from mlx_one.text.loading import load_text_model
    from mlx_one.vision.loading import load_vlm_model
    from mlx_one.vision.messages import prepare_messages

    if not os.environ.get("MLX_ONE_LFM3_DIR"):
        pytest.skip("set MLX_ONE_LFM3_DIR to local LiquidAI checkpoint directories")
    root = Path(os.environ["MLX_ONE_LFM3_DIR"])
    prefix = "LFM3-" + family
    vl = family == "VL-2B"
    target = (load_vlm_model if vl else load_text_model)(
        root / (prefix + "-MLX-4bit"), offline=True
    )
    draft = load_dspark(target, root / (prefix + "-DSpark"), offline=True)
    if vl:
        from PIL import Image

        content = [
            {"type": "image", "image": Image.new("RGB", (256, 256), "blue")},
            {"type": "text", "text": "What color is the picture?"},
        ]
        prompt, images = prepare_messages(target, [{"role": "user", "content": content}])
    else:
        prompt, images = "def fibonacci(n):\n    ", ()
    baseline = generate_dspark(target, prompt, images=images, max_tokens=32)
    result = generate_dspark(target, prompt, draft, images=images, max_tokens=32)
    assert baseline.token_ids == result.token_ids
    assert result.rounds and 0 < result.accepted <= result.drafted
    if vl:
        assert "blue" in result.text.lower()
