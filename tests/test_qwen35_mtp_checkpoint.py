"""Standalone R5 predictor compatibility on CPU, before MLX allocates weights."""

import json
import math
from copy import deepcopy

import pytest

from mlx_one.models.vision_language.qwen3_5.config import Qwen3_5Config
from mlx_one.models.vision_language.qwen3_5.mtp_checkpoint import inspect_mtp_checkpoint
from mlx_one.models.vision_language.qwen3_5.weights import weight_contract


@pytest.fixture
def pair(tmp_path):
    target = tmp_path / "target"
    predictor = tmp_path / "predictor"
    target.mkdir()
    predictor.mkdir()
    text = dict(model_type="qwen3_5_text", hidden_size=64, intermediate_size=128,
                vocab_size=128, num_attention_heads=2, num_key_value_heads=1,
                head_dim=64, rms_norm_eps=1e-6, hidden_act="silu", attention_bias=False,
                attn_output_gate=True, mtp_num_hidden_layers=1,
                mtp_use_dedicated_embeddings=False, tie_word_embeddings=True,
                rope_parameters={"rope_theta": 10000000})
    target_data = {"model_type": "qwen3_5", "text_config": text,
                   "vision_config": {"out_hidden_size": 64}}
    draft = {"model_type": "qwen3_5_mtp", "text_config": deepcopy(text)}
    for path, data in ((target, target_data), (predictor, draft)):
        (path / "config.json").write_text(json.dumps(data))
        (path / "tokenizer.json").write_text(json.dumps({
            "model": {"vocab": {"alpha": 1, "beta": 2}},
            "added_tokens": [{"id": 11, "content": "<eos>"}],
        }))
    contract = weight_contract(Qwen3_5Config.from_dict(target_data))
    shapes = {key.removeprefix("mtp."): contract.expected[key] for key in contract.optional}
    return target, predictor, draft, shapes


def write_weights(path, shapes, *, q4=False, missing=None):
    layout = {}
    for name, shape in shapes.items():
        if name == missing:
            continue
        if q4 and len(shape) == 2:
            rows, columns = shape
            layout[name] = ("U32", (rows, columns // 8))
            layer = name.removesuffix(".weight")
            for suffix in ("scales", "biases"):
                layout[f"{layer}.{suffix}"] = ("BF16", (rows, columns // 64))
        else:
            layout[name] = ("BF16", shape)
    header = {}
    start = 0
    for name, (dtype, shape) in layout.items():
        end = start + math.prod(shape) * (4 if dtype == "U32" else 2)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
        start = end
    encoded = json.dumps(header).encode()
    (path / "model.safetensors").write_bytes(len(encoded).to_bytes(8, "little")
                                             + encoded + bytes(start))


@pytest.mark.parametrize("q4, count", [(False, 15), (True, 31)])
def test_standalone_header(pair, q4, count):
    target, predictor, draft, shapes = pair
    if q4:
        draft["quantization"] = {"bits": 4, "mode": "affine", "group_size": 64}
        (predictor / "config.json").write_text(json.dumps(draft))
    path = target / "tokenizer.json"
    tokenizer = json.loads(path.read_text())
    # A target-only control token needs no sidecar embedding.
    tokenizer["added_tokens"].append({"id": 12, "content": "<new>"})
    path.write_text(json.dumps(tokenizer))
    write_weights(predictor, shapes, q4=q4)
    checked = inspect_mtp_checkpoint(target, predictor)
    assert checked.tensor_count == count
    assert checked.precision == ("q4" if q4 else "bf16")
    assert len(checked.tokenizer_sha256) == 64


@pytest.mark.parametrize("case, message", [
    ("missing", "missing tensors fc.weight"),
    ("shape", "fc.weight is"),
    ("rope", "differs in rope_parameters"),
    ("vocabulary", "vocabulary ID maps differ"),
    ("quantization", "group-64 affine Q4"),
])
def test_incompatible_predictor(pair, case, message):
    target, predictor, draft, shapes = pair
    if case == "shape":
        shapes["fc.weight"] = (64, 64)
    if case == "rope":
        draft["text_config"]["rope_parameters"]["rope_theta"] = 10000
    if case == "quantization":
        draft["quantization"] = {"bits": 4, "mode": "affine", "group_size": 32}
    if case == "vocabulary":
        path = predictor / "tokenizer.json"
        tokenizer = json.loads(path.read_text())
        tokenizer["model"]["vocab"]["beta"] = 3
        path.write_text(json.dumps(tokenizer))
    write_weights(predictor, shapes, missing="fc.weight" if case == "missing" else None)
    (predictor / "config.json").write_text(json.dumps(draft))
    with pytest.raises(ValueError, match=message):
        inspect_mtp_checkpoint(target, predictor)
