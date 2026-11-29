"""Header-only compatibility check for standalone dense Qwen3.5 MTP weights."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open

from mlx_one.core.quantization import quantization_config
from mlx_one.models.vision_language.qwen3_5.config import Qwen3_5Config, Qwen3_5TextConfig
from mlx_one.models.vision_language.qwen3_5.weights import weight_contract

_PREDICTOR_FIELDS = (
    "hidden_size", "intermediate_size", "vocab_size", "num_attention_heads",
    "num_key_value_heads", "head_dim", "rms_norm_eps", "hidden_act", "attention_bias",
    "attn_output_gate", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings",
    "tie_word_embeddings", "rope_parameters",
)
_Q4 = {"mode": "affine", "bits": 4, "group_size": 64}


@dataclass(frozen=True)
class MTPCheckpoint:
    weights: Path
    precision: str
    tensor_count: int
    tokenizer_sha256: str


def _check_vocabulary(target, predictor, vocab_size):
    # The predictor consumes target IDs and borrows the target embeddings/head.
    # It has no text encoder, so the ID map and shared special tokens are the ABI.
    vocabularies = []
    additions = []
    for tokenizer in (target, predictor):
        model = tokenizer.get("model")
        vocabulary = model.get("vocab") if isinstance(model, dict) else None
        tokens = tokenizer.get("added_tokens", [])
        if not isinstance(vocabulary, dict) or not vocabulary:
            raise ValueError("predictor compatibility requires a tokenizer vocabulary")
        if (not isinstance(tokens, list)
                or any(not isinstance(item, dict) or type(item.get("id")) is not int
                       or not isinstance(item.get("content"), str) for item in tokens)):
            raise ValueError("tokenizer has invalid added-token metadata")
        by_id = {item["id"]: item for item in tokens}
        if len(by_id) != len(tokens):
            raise ValueError("tokenizer has duplicate added token IDs")
        if any(type(index) is not int or not 0 <= index < vocab_size
               for index in (*vocabulary.values(), *by_id)):
            raise ValueError("tokenizer vocabulary IDs exceed the shared embedding")
        vocabularies.append(vocabulary)
        additions.append(by_id)
    target_vocab, predictor_vocab = vocabularies
    target_added, predictor_added = additions
    if target_vocab != predictor_vocab:
        raise ValueError("target/predictor vocabulary ID maps differ")
    if any(target_added.get(index) != item for index, item in predictor_added.items()):
        raise ValueError("target/predictor shared added tokens differ")
    return hashlib.sha256(json.dumps(
        {"vocab": target_vocab, "added_tokens": target_added},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def inspect_mtp_checkpoint(target: Path, predictor: Path) -> MTPCheckpoint:
    """Validate the target/predictor pair before allocating model parameters."""
    from mlx_one.text.loading import _checkpoint_files, _read_json

    target_data = _read_json(target / "config.json")
    if target_data.get("model_type") != "qwen3_5":
        raise ValueError("native MTP requires a dense Qwen3.5 target")
    config = Qwen3_5Config.from_dict(target_data)
    predictor_data = _read_json(predictor / "config.json")
    text = predictor_data.get("text_config")
    if (predictor_data.get("model_type") != "qwen3_5_mtp" or not isinstance(text, dict)
            or text.get("model_type") != "qwen3_5_text" or text.get("num_experts", 0)):
        raise ValueError("standalone predictor must declare dense qwen3_5_mtp")
    missing = sorted(set(_PREDICTOR_FIELDS) - text.keys())
    if missing:
        raise ValueError(f"predictor configuration lacks {', '.join(missing)}")
    predictor_config = Qwen3_5TextConfig.from_dict(text)
    differences = [key for key in _PREDICTOR_FIELDS
                   if getattr(config.text_config, key) != getattr(predictor_config, key)]
    if differences:
        raise ValueError(f"target/predictor configuration differs in {', '.join(differences)}")
    target_tokenizer = _check_vocabulary(
        _read_json(target / "tokenizer.json"), _read_json(predictor / "tokenizer.json"),
        config.text_config.vocab_size)

    quantization = quantization_config(predictor_data.get("quantization"))
    declared = quantization_config(predictor_data.get("quantization_config", quantization))
    if quantization not in ({}, _Q4) or declared != quantization:
        raise ValueError("standalone predictor requires BF16 or group-64 affine Q4")
    expected = {}
    contract = weight_contract(config)
    for key in sorted(contract.optional):
        name = key.removeprefix("mtp.")
        shape = contract.expected[key]
        if quantization and len(shape) == 2:
            rows, columns = shape
            if columns % _Q4["group_size"]:
                raise ValueError(f"predictor grouping is incompatible with {name}")
            projection = name.removesuffix(".weight")
            expected[name] = ("U32", (rows, columns // 8))
            for suffix in ("scales", "biases"):
                expected[f"{projection}.{suffix}"] = ("BF16", (rows, columns // 64))
        else:
            expected[name] = ("BF16", shape)

    files, index = _checkpoint_files(predictor)
    if len(files) != 1:
        raise ValueError("standalone predictor requires a single safetensors weight file")
    (weights,) = files
    with safe_open(weights, framework="numpy") as header:
        names = set(header.keys())
        if index is not None and index != dict.fromkeys(names, weights.name):
            raise ValueError("predictor index does not match its safetensors header")
        actual = {}
        for name in names:
            item = header.get_slice(name)
            actual[name] = item.get_dtype(), tuple(item.get_shape())
    problems = []
    if expected.keys() - actual.keys():
        problems.append(f"missing tensors {', '.join(sorted(expected.keys() - actual.keys()))}")
    if actual.keys() - expected.keys():
        problems.append(f"unexpected tensors {', '.join(sorted(actual.keys() - expected.keys()))}")
    for name in sorted(expected.keys() & actual.keys()):
        if actual[name] != expected[name]:
            problems.append(f"{name} is {actual[name]}, expected {expected[name]}")
    if problems:
        raise ValueError("incompatible predictor header. " + ". ".join(problems))
    return MTPCheckpoint(weights, "q4" if quantization else "bf16", len(actual), target_tokenizer)


def main() -> None:
    import argparse

    from safetensors import SafetensorError

    from mlx_one.text.loading import TextModelLoadError

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("predictor", type=Path)
    args = parser.parse_args()
    try:
        checked = inspect_mtp_checkpoint(args.target, args.predictor)
    except (OSError, ValueError, SafetensorError, TextModelLoadError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"precision": checked.precision, "tensor_count": checked.tensor_count,
                      "tokenizer_sha256": checked.tokenizer_sha256}))


if __name__ == "__main__":
    main()
