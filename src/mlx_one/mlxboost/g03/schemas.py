"""G03 contracts; separate from Phase 0 demo and existing model qualification."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields

Q4 = "quantized_gemv_q4"
Q8 = "quantized_gemv_q8"
OPERATIONS = {4: Q4, 8: Q8}
TOLERANCES = {"float16": (1e-2, 1e-2), "bfloat16": (5e-2, 1e-2)}
THREADGROUPS = (64, 128, 256)


@dataclass(frozen=True)
class G03Config:
    enabled: bool = False
    strict: bool = False
    experimental: bool = False
    threadgroup_size: int = 128

    def __post_init__(self):
        if any(type(getattr(self, k)) is not bool for k in ("enabled", "strict", "experimental")):
            raise TypeError("G03 switches must be boolean")
        if type(self.threadgroup_size) is not int or self.threadgroup_size not in THREADGROUPS:
            raise ValueError("G03 threadgroup must be 64/128/256")
        if self.experimental and not self.enabled:
            raise ValueError("experimental G03 requires explicit enablement")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        values = [env.get(k, "0") for k in ("MLX_ONE_G03", "MLX_ONE_G03_STRICT")]
        if any(v not in {"0", "1"} for v in values):
            raise ValueError("G03 environment switches must be 0 or 1")
        return cls(enabled=values[0] == "1", strict=values[1] == "1")


def row_strides(shape):
    result, stride = [], 1
    for dim in reversed(shape):
        result.append(stride)
        stride *= max(1, dim)
    return tuple(reversed(result))


@dataclass(frozen=True)
class GemvRequest:
    operation: str
    bits: int
    group_size: int
    shape: tuple[int, ...]
    weight_shape: tuple[int, ...]
    scales_shape: tuple[int, ...]
    biases_shape: tuple[int, ...]
    strides: tuple[int, ...]
    weight_strides: tuple[int, ...]
    scales_strides: tuple[int, ...]
    biases_strides: tuple[int, ...]
    dtype: str = "float16"
    weight_dtype: str = "uint32"
    scales_dtype: str = "float16"
    biases_dtype: str = "float16"
    encoding: str = "mlx_affine_uint32"
    layout: str = "row_contiguous"
    chip: str = "unknown"
    gpu_architecture: str = "unknown"
    os_version: str = "unknown"
    mlx_version: str = "0.32.2"
    mlx_metal_version: str = "0.32.2"
    mlx_build_sha256: str = ""
    stream_device: str = "gpu"
    model_architecture: str | None = None
    model_identity: str | None = None
    context_tokens: int | None = None
    output_tokens: int | None = None
    execution_mode: str = "inference"
    cache_mode: str = "none"

    def __post_init__(self):
        for field in fields(self):
            if field.name.endswith(("shape", "strides")) and not isinstance(
                getattr(self, field.name), tuple
            ):
                raise TypeError("G03 tensor geometry must use immutable tuples")

    def capability_failure(self):
        if (
            type(self.bits) is not int
            or self.bits not in OPERATIONS
            or self.operation != OPERATIONS[self.bits]
            or self.encoding != "mlx_affine_uint32"
            or type(self.group_size) is not int
            or self.group_size not in {32, 64, 128}
        ):
            return "unsupported_quantization"
        if self.mlx_version != "0.32.2" or self.mlx_metal_version != "0.32.2":
            return "mlx_version_mismatch"
        if (
            self.dtype not in TOLERANCES
            or self.weight_dtype != "uint32"
            or self.scales_dtype != self.dtype
            or self.biases_dtype != self.dtype
        ):
            return "unsupported_dtype"
        for shape in (self.shape, self.weight_shape, self.scales_shape, self.biases_shape):
            if any(type(d) is not int or d < 1 or d >= 2**31 for d in shape):
                return "unsupported_shape"
        if not self.shape or len(self.weight_shape) != 2 or len(self.scales_shape) != 2:
            return "unsupported_shape"
        k = self.shape[-1]
        n = self.weight_shape[0]
        if (
            math.prod(self.shape[:-1]) != 1
            or k % self.group_size
            or self.weight_shape != (n, k // (32 // self.bits))
            or self.scales_shape != (n, k // self.group_size)
            or self.biases_shape != self.scales_shape
        ):
            return "unsupported_shape"
        if self.layout != "row_contiguous":
            return "unsupported_layout"
        for shape, strides in (
            (self.shape, self.strides),
            (self.weight_shape, self.weight_strides),
            (self.scales_shape, self.scales_strides),
            (self.biases_shape, self.biases_strides),
        ):
            if strides != row_strides(shape):
                return "unsupported_layout"
        if self.stream_device != "gpu":
            return "unsupported_stream"
        if self.execution_mode != "inference" or self.cache_mode != "none":
            return "reference_selected"
        if self.chip == "unknown" or self.gpu_architecture == "unknown":
            return "unsupported_chip"
        if self.model_architecture is not None and not self.model_identity:
            return "missing_model_identity"
        return None


def request_from_mapping(data):
    data = dict(data)
    for field in fields(GemvRequest):
        if field.name.endswith(("shape", "strides")):
            data[field.name] = tuple(data[field.name])
    return GemvRequest(**data)


def geometry_key(request):
    from mlx_one.mlxboost.native.registry import digest_json

    return digest_json(
        dict(
            operation=request.operation,
            bits=request.bits,
            group_size=request.group_size,
            dtype=request.dtype,
            shape=[1, request.shape[-1]],
            weight_shape=request.weight_shape,
            scales_dtype=request.scales_dtype,
            biases_dtype=request.biases_dtype,
            layout=request.layout,
        )
    )
