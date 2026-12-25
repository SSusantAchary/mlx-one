"""UMT5 tokenizer wrapper for Wan 2.1 and Wan 2.2."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class WanT5Tokenizer:
    """Pure tokenizer wrapper using the HuggingFace tokenizers library."""

    def __init__(self, tokenizer_path: str | Path):
        from tokenizers import Tokenizer

        path = Path(tokenizer_path)
        if not path.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {path}")
        self._tokenizer = Tokenizer.from_file(str(path))
        pad = self._tokenizer.token_to_id("<pad>")
        self.pad_token_id = 0 if pad is None else int(pad)

    def encode_ids(
        self,
        text: str,
        *,
        max_length: int = 512,
        padding: str = "max_length",
        truncation: bool = True,
    ) -> tuple[list[int], list[int]]:
        encoded = self._tokenizer.encode(text)
        input_ids = list(encoded.ids)
        if truncation and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
        attention_mask = [1] * len(input_ids)
        if padding == "max_length" and len(input_ids) < max_length:
            pad_length = max_length - len(input_ids)
            input_ids = input_ids + [self.pad_token_id] * pad_length
            attention_mask = attention_mask + [0] * pad_length
        return input_ids, attention_mask

    def __call__(
        self,
        text: str,
        max_length: int = 512,
        padding: str = "max_length",
        truncation: bool = True,
    ) -> dict[str, Any]:
        import mlx.core as mx

        input_ids, attention_mask = self.encode_ids(
            text, max_length=max_length, padding=padding, truncation=truncation
        )
        return {
            "input_ids": mx.array([input_ids], dtype=mx.int32),
            "attention_mask": mx.array([attention_mask], dtype=mx.int32),
        }
