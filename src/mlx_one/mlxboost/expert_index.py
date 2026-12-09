"""Byte-addressed index over packed GPT-OSS expert tensors.

The checkpoint stores each expert projection as a stacked safetensors tensor
``(experts, outputs, packed_inputs)``.  This module records the absolute byte
range of every per-expert slice so a bounded reader can fetch one expert with a
single positioned read, without loading the full stacked tensor.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_DTYPE_ITEMSIZE = {"U32": 4, "U8": 1, "BF16": 2, "F16": 2, "F32": 4}
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_COMPONENTS = ("weight", "scales", "bias")


class ExpertIndexError(RuntimeError):
    """Raised when the checkpoint layout or identity does not match."""


@dataclass(frozen=True)
class TensorLocation:
    shard: str
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class ExpertSlice:
    layer: int
    expert: int
    projection: str
    component: str
    location: TensorLocation


class ExpertIndex:
    """Read-only index of per-expert byte ranges in a safetensors checkpoint."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        revision: str | None = None,
        expected_files: dict[str, dict] | None = None,
        num_layers: int | None = None,
        num_experts: int | None = None,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
    ) -> None:
        self.root = Path(checkpoint_dir)
        self.revision = revision
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self._locations: dict[tuple[int, int, str, str], TensorLocation] = {}
        self._fds: dict[str, int] = {}
        self._headers: dict[str, tuple[int, int]] = {}
        self._validate_identity(expected_files)
        try:
            self._build()
            self._validate_contract()
        except BaseException:
            self.close()
            raise

    def _validate_identity(self, expected_files: dict[str, dict] | None) -> None:
        if expected_files is None:
            return
        for name, meta in expected_files.items():
            path = self.root / name
            if not path.exists():
                raise ExpertIndexError(f"missing checkpoint file: {name}")
            actual = path.stat().st_size
            expected = meta.get("bytes")
            if expected is not None and actual != expected:
                raise ExpertIndexError(
                    f"checkpoint file size mismatch for {name}: {actual} != {expected}"
                )

    def _build(self) -> None:
        index_path = self.root / "model.safetensors.index.json"
        if not index_path.exists():
            raise ExpertIndexError("missing model.safetensors.index.json")
        weight_map = json.loads(index_path.read_text())["weight_map"]
        seen_tensors = set()
        shards = sorted(set(weight_map.values()))
        for shard in shards:
            path = self.root / shard
            if not path.exists():
                raise ExpertIndexError(f"missing shard: {shard}")
            fd = os.open(path, os.O_RDONLY)
            self._fds[shard] = fd
            header_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            header = json.loads(os.pread(fd, header_len, 8))
            data_start = 8 + header_len
            self._headers[shard] = (header_len, data_start)
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                parsed = self._parse_name(name)
                if parsed is None:
                    continue
                if name in seen_tensors:
                    raise ExpertIndexError(f"duplicate expert tensor: {name}")
                if weight_map.get(name) != shard:
                    raise ExpertIndexError(f"expert tensor does not match manifest shard: {name}")
                seen_tensors.add(name)
                layer, projection, component = parsed
                shape = tuple(meta["shape"])
                dtype = meta["dtype"]
                if len(shape) < 2:
                    raise ExpertIndexError(f"unexpected expert tensor rank: {name}")
                experts = shape[0]
                if self.num_experts is not None and experts != self.num_experts:
                    raise ExpertIndexError(
                        f"expert count mismatch for {name}: {experts} != {self.num_experts}"
                    )
                start, end = meta["data_offsets"]
                if start < 0 or end < start or data_start + end > path.stat().st_size:
                    raise ExpertIndexError(
                        f"expert tensor range is outside the shard: {name} "
                        f"[{start}, {end}) in {path.stat().st_size} bytes"
                    )
                total = end - start
                if total % experts:
                    raise ExpertIndexError(f"expert tensor is not evenly stacked: {name}")
                per_expert = total // experts
                itemsize = _DTYPE_ITEMSIZE.get(dtype)
                if itemsize is None:
                    raise ExpertIndexError(f"unsupported expert dtype {dtype} for {name}")
                expected = int(np.prod(shape[1:])) * itemsize
                if per_expert != expected:
                    raise ExpertIndexError(
                        f"expert slice size mismatch for {name}: {per_expert} != {expected}"
                    )
                for expert in range(experts):
                    self._locations[(layer, expert, projection, component)] = TensorLocation(
                        shard=shard,
                        offset=data_start + start + expert * per_expert,
                        nbytes=per_expert,
                        shape=shape[1:],
                        dtype=dtype,
                    )
        if not self._locations:
            raise ExpertIndexError("no expert tensors found in checkpoint")
        layers = {key[0] for key in self._locations}
        self.num_layers = max(layers) + 1 if self.num_layers is None else self.num_layers
        if self.num_experts is None:
            self.num_experts = max(key[1] for key in self._locations) + 1

    def _validate_contract(self) -> None:
        """Require every configured expert tensor with the MXFP4 layout."""
        expected_dtype = {"weight": "U32", "scales": "U8", "bias": "BF16"}
        for layer in range(self.num_layers):
            for expert in range(self.num_experts):
                for projection in _PROJECTIONS:
                    for component in _COMPONENTS:
                        loc = self._locations.get((layer, expert, projection, component))
                        if loc is None:
                            raise ExpertIndexError(
                                "missing expert tensor: "
                                f"layer={layer} expert={expert} "
                                f"{projection}.{component}"
                            )
                        if loc.dtype != expected_dtype[component]:
                            raise ExpertIndexError(
                                f"wrong dtype for layer={layer} expert={expert} "
                                f"{projection}.{component}: {loc.dtype} != "
                                f"{expected_dtype[component]}"
                            )
                        if self.hidden_size is not None and self.intermediate_size is not None:
                            self._validate_shape(layer, expert, projection, component, loc)

    def _validate_shape(self, layer, expert, projection, component, loc) -> None:
        hidden, intermediate = self.hidden_size, self.intermediate_size
        if projection in ("gate_proj", "up_proj"):
            outputs, inputs = intermediate, hidden
        else:
            outputs, inputs = hidden, intermediate
        if component == "weight":
            expected = (outputs, inputs // 8)
        elif component == "scales":
            expected = (outputs, inputs // 32)
        else:
            expected = (outputs,)
        if tuple(loc.shape) != expected:
            raise ExpertIndexError(
                f"wrong shape for layer={layer} expert={expert} "
                f"{projection}.{component}: {tuple(loc.shape)} != {expected}"
            )

    @staticmethod
    def _parse_name(name: str) -> tuple[int, str, str] | None:
        parts = name.split(".")
        if len(parts) != 7 or parts[0] != "model" or parts[1] != "layers":
            return None
        if parts[3] != "mlp" or parts[4] != "experts":
            return None
        try:
            layer = int(parts[2])
        except ValueError:
            return None
        projection, component = parts[5], parts[6]
        if projection not in _PROJECTIONS or component not in _COMPONENTS:
            return None
        return layer, projection, component

    def location(self, layer: int, expert: int, projection: str, component: str) -> TensorLocation:
        try:
            return self._locations[(layer, expert, projection, component)]
        except KeyError as exc:
            raise ExpertIndexError(
                f"no expert tensor for layer={layer} expert={expert} "
                f"projection={projection} component={component}"
            ) from exc

    def fd(self, shard: str) -> int:
        try:
            return self._fds[shard]
        except KeyError as exc:
            raise ExpertIndexError(f"shard is not open: {shard}") from exc

    def read(self, layer: int, expert: int, projection: str, component: str) -> np.ndarray:
        loc = self.location(layer, expert, projection, component)
        fd = self._fds[loc.shard]
        data = os.pread(fd, loc.nbytes, loc.offset)
        if len(data) != loc.nbytes:
            raise ExpertIndexError(
                f"truncated read for layer={layer} expert={expert} "
                f"{projection}.{component}: {len(data)} != {loc.nbytes}"
            )
        dtype = {
            "U32": np.uint32,
            "U8": np.uint8,
            "BF16": np.uint16,
            "F16": np.float16,
            "F32": np.float32,
        }[loc.dtype]
        return np.frombuffer(data, dtype=dtype).reshape(loc.shape)

    def expert_nbytes(self, layer: int, expert: int) -> int:
        return sum(
            self.location(layer, expert, projection, component).nbytes
            for projection in _PROJECTIONS
            for component in _COMPONENTS
        )

    def total_expert_nbytes(self) -> int:
        return sum(
            loc.nbytes
            for (layer, expert, projection, component), loc in self._locations.items()
            if component == "weight"
        ) + sum(
            loc.nbytes
            for (layer, expert, projection, component), loc in self._locations.items()
            if component != "weight"
        )

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> ExpertIndex:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
