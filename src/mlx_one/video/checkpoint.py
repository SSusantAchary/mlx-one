"""Pinned checkpoint discovery, strict inventory validation, and weight loading."""

from __future__ import annotations

import codecs
import hashlib
import json
import pickle
import struct
import zipfile
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

import numpy as np

from .profiles import VideoProfile, artifact_lock

_SMALL_FILE_LIMIT = 32 * 1024**2
_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


class CheckpointError(RuntimeError):
    """A checkpoint asset or tensor failed validation."""


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError(f"duplicate checkpoint key: {key}")
        result[key] = value
    return result


def file_digest(path: Path) -> str:
    """Compute SHA-256 using bounded file reads."""
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024**2), b""):
            digest.update(chunk)
        return digest.hexdigest()


def tensor_header(path: Path) -> dict:
    """Read tensor names, shapes and dtypes without allocating weight buffers."""
    with path.open("rb") as source:
        prefix = source.read(8)
        size = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 2 <= size <= 64 * 1024**2:
            raise CheckpointError(f"invalid safetensors header in {path.name}")
        header = json.loads(source.read(size), object_pairs_hook=_unique_pairs)
    if not isinstance(header, dict):
        raise CheckpointError(f"invalid safetensors tensor inventory in {path.name}")
    header.pop("__metadata__", None)
    for spec in header.values():
        if (
            not isinstance(spec, dict)
            or spec.keys() != {"dtype", "shape", "data_offsets"}
            or not isinstance(spec["dtype"], str)
            or spec["dtype"] not in _DTYPE_SIZES
            or not isinstance(spec["shape"], list)
            or any(type(axis) is not int or axis < 0 for axis in spec["shape"])
            or not isinstance(spec["data_offsets"], list)
            or len(spec["data_offsets"]) != 2
            or any(type(offset) is not int for offset in spec["data_offsets"])
        ):
            raise CheckpointError(f"invalid safetensors tensor metadata in {path.name}")
    end = 0
    for spec in sorted(header.values(), key=lambda value: value["data_offsets"]):
        start, stop = spec["data_offsets"]
        if start != end or stop - start != prod(spec["shape"]) * _DTYPE_SIZES[spec["dtype"]]:
            raise CheckpointError(f"invalid safetensors offsets in {path.name}")
        end = stop
    if 8 + size + end != path.stat().st_size:
        raise CheckpointError(f"incomplete safetensors file: {path.name}")
    return {key: [spec["dtype"], spec["shape"]] for key, spec in header.items()}


def header_digest(header: dict) -> str:
    """Hash the canonical set of checkpoint tensor names, dtypes and shapes."""
    return hashlib.sha256(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class VideoCheckpoint:
    """Resolved checkpoint with verified pinned assets."""

    root: Path
    profile: VideoProfile
    lock: dict

    def path(self, name: str) -> Path:
        return self.root / name

    def config(self, name: str = "config.json") -> dict:
        path = self.root / name
        if not path.is_file():
            raise CheckpointError(f"checkpoint is missing configuration: {name}")
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs)
        if not isinstance(value, dict):
            raise CheckpointError(f"expected an object in {name}")
        return value


def resolve_checkpoint(
    profile: VideoProfile,
    checkpoint: str | Path | None,
    *,
    offline: bool = False,
    verify_digests: bool = False,
) -> VideoCheckpoint:
    """Resolve a pinned local or cached checkpoint and verify its assets."""
    lock = artifact_lock(profile)
    if checkpoint is None:
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                profile.model,
                revision=profile.revision,
                allow_patterns=list(lock["files"]),
                local_files_only=offline,
            )
        )
    else:
        root = Path(checkpoint).expanduser().resolve()
        if not root.is_dir():
            raise CheckpointError(f"video checkpoint directory does not exist: {root}")
    for name, expected in lock["files"].items():
        path = root / name
        if not path.is_file():
            raise CheckpointError(f"video checkpoint is missing a pinned asset: {name}")
        if path.stat().st_size != expected["size"]:
            raise CheckpointError(
                f"video checkpoint asset has the wrong size: {name} "
                f"({path.stat().st_size} != {expected['size']})"
            )
        if verify_digests or expected["size"] <= _SMALL_FILE_LIMIT:
            if file_digest(path) != expected["sha256"]:
                raise CheckpointError(
                    f"video checkpoint asset differs from the pinned revision: {name}"
                )
    return VideoCheckpoint(root, profile, lock)


def _inventory_shape(value):
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and isinstance(value[0], (tuple, list))
        and isinstance(value[1], str)
    ):
        return value[0]
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], (tuple, list))
    ):
        return value[1]
    return value


def validate_inventory(
    component: str,
    actual: dict[
        str,
        tuple[tuple[int, ...], str] | tuple[str, tuple[int, ...]] | tuple[int, ...],
    ],
    expected: dict[str, tuple[int, ...]],
    *,
    allow_extra: bool = False,
) -> None:
    """Validate required tensor names and shapes before loading weights."""
    missing = sorted(expected.keys() - actual.keys())
    if missing:
        raise CheckpointError(f"{component}: missing tensor {missing[0]}")
    unexpected = sorted(actual.keys() - expected.keys())
    if unexpected and not allow_extra:
        raise CheckpointError(f"{component}: unexpected tensor {unexpected[0]}")
    for name, expected_shape in expected.items():
        shape = _inventory_shape(actual[name])
        if tuple(shape) != tuple(expected_shape):
            raise CheckpointError(
                f"{component}: tensor {name} has shape {tuple(shape)}, "
                f"expected {tuple(expected_shape)}"
            )


def load_weights_into_module(
    component: str,
    module,
    weights: dict[str, Any] | Iterable[tuple[str, Any]],
    *,
    dtype=None,
    allow_extra: bool = False,
    ignore: Iterable[str] = (),
):
    """Match complete native parameters and evaluate each weight before attachment."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    expected = dict(tree_flatten(module.parameters()))
    ignored = set(ignore)
    for name in ignored:
        expected.pop(name, None)
    items = weights.items() if isinstance(weights, dict) else weights
    seen: set[str] = set()
    loaded = []
    for name, tensor in items:
        if name in ignored:
            continue
        if name in seen:
            raise CheckpointError(f"{component}: duplicate tensor {name}")
        if name not in expected:
            if allow_extra:
                continue
            raise CheckpointError(f"{component}: unexpected tensor {name}")
        expected_shape = tuple(expected[name].shape)
        if tuple(tensor.shape) != expected_shape:
            raise CheckpointError(
                f"{component}: tensor {name} has shape {tuple(tensor.shape)}, "
                f"expected {expected_shape}"
            )
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.astype(dtype)
        mx.eval(tensor)
        loaded.append((name, tensor))
        seen.add(name)
    missing = sorted(expected.keys() - seen)
    if missing:
        raise CheckpointError(f"{component}: missing tensor {missing[0]}")
    module.load_weights(loaded, strict=False)
    module.eval()
    return module


def iter_safetensors(
    component: str,
    paths: Iterable[Path],
    *,
    dtype=None,
) -> Iterator[tuple[str, Any]]:
    """Yield evaluated tensors from one or more safetensors shards."""
    import mlx.core as mx

    for path in paths:
        if not path.is_file():
            raise CheckpointError(f"{component}: missing weight shard {path.name}")
        try:
            arrays = mx.load(str(path))
        except Exception as exc:  # noqa: BLE001 - MLX raises varied load errors.
            raise CheckpointError(f"{component}: failed to load {path.name}: {exc}") from exc
        for name, tensor in arrays.items():
            if dtype is not None and tensor.dtype != dtype:
                tensor = tensor.astype(dtype)
            mx.eval(tensor)
            yield name, tensor
            del tensor


def load_safetensors_dict(
    component: str,
    paths: Iterable[Path],
    *,
    dtype=None,
) -> dict[str, Any]:
    """Load all tensors from safetensors shards into a dictionary."""
    result = {}
    for name, tensor in iter_safetensors(component, paths, dtype=dtype):
        if name in result:
            raise CheckpointError(f"{component}: duplicate tensor {name}")
        result[name] = tensor
    return result


class _StorageType:
    def __init__(self, name: str):
        self.name = name


class _StorageRef:
    def __init__(self, archive: _PthArchive, key: str, dtype_name: str, numel: int):
        self.archive = archive
        self.key = key
        self.dtype_name = dtype_name
        self.numel = numel

    def materialize(self) -> np.ndarray:
        return self.archive.read_storage(self.key, self.dtype_name, self.numel)


class _TensorRef:
    def __init__(
        self, storage: _StorageRef, offset: int, size: tuple[int, ...], stride: tuple[int, ...]
    ):
        self.storage = storage
        self.offset = offset
        self.size = size
        self.stride = stride

    @property
    def shape(self) -> tuple[int, ...]:
        return self.size

    @property
    def dtype_name(self) -> str:
        return self.storage.dtype_name

    def materialize(self) -> np.ndarray:
        storage = self.storage.materialize()
        if storage.ndim != 1:
            raise CheckpointError(f"PyTorch storage {self.storage.key} is not one-dimensional")
        if len(self.size) != len(self.stride):
            raise CheckpointError(
                f"PyTorch tensor has {len(self.size)} dimensions but {len(self.stride)} strides"
            )
        if any(axis < 0 for axis in self.size):
            raise CheckpointError(f"PyTorch tensor has a negative dimension: {self.size}")
        if self.offset < 0:
            raise CheckpointError(f"PyTorch tensor has a negative offset: {self.offset}")
        if any(axis == 0 for axis in self.size):
            return np.empty(self.size, dtype=storage.dtype)
        min_index = self.offset + sum(
            min(0, (dim - 1) * step) for dim, step in zip(self.size, self.stride, strict=True)
        )
        max_index = self.offset + sum(
            max(0, (dim - 1) * step) for dim, step in zip(self.size, self.stride, strict=True)
        )
        if min_index < 0 or max_index >= storage.size:
            raise CheckpointError(
                f"PyTorch tensor references elements {min_index}..{max_index} "
                f"outside storage {self.storage.key} with {storage.size} elements "
                f"(offset={self.offset}, shape={self.size}, stride={self.stride})"
            )
        itemsize = storage.dtype.itemsize
        base = storage[min_index:]
        relative_offset = self.offset - min_index
        byte_strides = tuple(step * itemsize for step in self.stride)
        view = np.lib.stride_tricks.as_strided(
            base[relative_offset:],
            shape=self.size,
            strides=byte_strides,
            writeable=False,
        )
        return np.array(view, copy=True, order="C")

    def to_mx(self, dtype=None):
        import mlx.core as mx

        array = self.materialize()
        if self.dtype_name == "BFloat16Storage":
            result = mx.array(array.view(np.uint16)).view(mx.bfloat16)
        else:
            result = mx.array(array)
        if dtype is not None and result.dtype != dtype:
            result = result.astype(dtype)
        return result


def _rebuild_tensor_v2(
    storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None
):
    del requires_grad, backward_hooks, metadata
    return _TensorRef(
        storage,
        int(storage_offset),
        tuple(int(axis) for axis in size),
        tuple(int(axis) for axis in stride),
    )


def _rebuild_parameter(data, requires_grad, backward_hooks):
    del requires_grad, backward_hooks
    return data


def _rebuild_parameter_with_state(data, requires_grad, backward_hooks, state):
    del requires_grad, backward_hooks, state
    return data


def _make_parameter(data, requires_grad=True):
    del requires_grad
    return data


_STORAGE_DTYPES = {
    "FloatStorage": "<f4",
    "DoubleStorage": "<f8",
    "HalfStorage": "<f2",
    "BFloat16Storage": "<u2",
    "LongStorage": "<i8",
    "IntStorage": "<i4",
    "ShortStorage": "<i2",
    "CharStorage": "i1",
    "ByteStorage": "u1",
    "BoolStorage": "?",
}


class _PthArchive:
    def __init__(self, path: Path):
        self.path = path
        try:
            self.zf = zipfile.ZipFile(path)
        except Exception as exc:  # noqa: BLE001 - zipfile raises varied errors.
            raise CheckpointError(f"failed to open PyTorch checkpoint {path.name}: {exc}") from exc
        names = self.zf.namelist()
        self.data_pkl = next(
            (name for name in names if name == "data.pkl" or name.endswith("/data.pkl")), None
        )
        if self.data_pkl is None:
            self.zf.close()
            raise CheckpointError(f"PyTorch checkpoint {path.name} has no data.pkl")
        self.storage_members = {}
        for name in names:
            if name == "data" or name.endswith("/data"):
                continue
            if "/data/" in name:
                key = name.rsplit("/data/", 1)[1]
            elif name.startswith("data/"):
                key = name[len("data/") :]
            else:
                continue
            if key.isdigit():
                self.storage_members[key] = name

    def read_storage(self, key: str, dtype_name: str, numel: int) -> np.ndarray:
        member = self.storage_members.get(key)
        if member is None:
            raise CheckpointError(f"PyTorch checkpoint {self.path.name} is missing storage {key}")
        dtype = _STORAGE_DTYPES.get(dtype_name)
        if dtype is None:
            raise CheckpointError(f"unsupported PyTorch storage type: {dtype_name}")
        with self.zf.open(member) as source:
            data = source.read()
        array = np.frombuffer(data, dtype=dtype)
        if array.size < numel:
            raise CheckpointError(
                f"PyTorch storage {key} has {array.size} elements, expected {numel}"
            )
        return array[:numel]

    def close(self) -> None:
        self.zf.close()


class _PthUnpickler(pickle.Unpickler):
    def __init__(self, file, archive: _PthArchive):
        super().__init__(file)
        self.archive = archive

    def find_class(self, module: str, name: str):
        if module == "torch._utils":
            if name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if name == "_rebuild_parameter":
                return _rebuild_parameter
            if name == "_rebuild_parameter_with_state":
                return _rebuild_parameter_with_state
        if module == "torch.nn.parameter" and name == "Parameter":
            return _make_parameter
        if module in ("torch", "torch.storage") and name.endswith("Storage"):
            return _StorageType(name)
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "_codecs" and name == "encode":
            return codecs.encode
        if module == "builtins" and name in {"set", "frozenset", "slice", "complex"}:
            import builtins

            return getattr(builtins, name)
        raise pickle.UnpicklingError(f"unsupported PyTorch checkpoint class: {module}.{name}")

    def persistent_load(self, pid):
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            storage_type, key, location, numel = pid[1], pid[2], pid[3], pid[4]
            del location
            dtype_name = (
                storage_type.name
                if isinstance(storage_type, _StorageType)
                else getattr(storage_type, "__name__", str(storage_type))
            )
            return _StorageRef(self.archive, str(key), dtype_name, int(numel))
        raise pickle.UnpicklingError(f"unsupported PyTorch persistent id: {pid!r}")


def _load_pth_metadata(path: Path) -> tuple[_PthArchive, OrderedDict]:
    archive = _PthArchive(path)
    try:
        with archive.zf.open(archive.data_pkl) as source:
            obj = _PthUnpickler(source, archive).load()
    except Exception:
        archive.close()
        raise
    if not isinstance(obj, OrderedDict):
        archive.close()
        raise CheckpointError(f"PyTorch checkpoint {path.name} does not contain a state dict")
    return archive, obj


def pth_tensor_inventory(path: Path) -> dict[str, tuple[tuple[int, ...], str]]:
    """Read tensor names, shapes and storage dtypes from a PyTorch zip checkpoint."""
    archive, obj = _load_pth_metadata(path)
    try:
        inventory = {}
        for key, value in obj.items():
            if isinstance(value, _TensorRef):
                inventory[key] = (value.shape, value.dtype_name)
        return inventory
    finally:
        archive.close()


def iter_pth_tensors(path: Path, *, dtype=None) -> Iterator[tuple[str, Any]]:
    """Yield evaluated tensors from a PyTorch zip checkpoint one at a time."""
    import mlx.core as mx

    archive, obj = _load_pth_metadata(path)
    try:
        for key, value in obj.items():
            if not isinstance(value, _TensorRef):
                continue
            tensor = value.to_mx(dtype)
            mx.eval(tensor)
            yield key, tensor
            del tensor
    finally:
        archive.close()


def load_pth_dict(path: Path, *, dtype=None) -> dict[str, Any]:
    """Load all tensors from a PyTorch zip checkpoint into a dictionary."""
    result = {}
    for key, tensor in iter_pth_tensors(path, dtype=dtype):
        if key in result:
            raise CheckpointError(f"duplicate tensor in {path.name}: {key}")
        result[key] = tensor
    return result
