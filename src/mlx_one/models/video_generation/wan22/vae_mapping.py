"""Single-pass Wan 2.2 VAE checkpoint mapping and validation."""

from __future__ import annotations

from collections.abc import Iterable

from mlx_one.video.checkpoint import CheckpointError

_SEQUENTIAL_MODULES = frozenset(
    {"downsamples", "upsamples", "middle", "head", "residual", "resample"}
)


def map_wan22_vae_key(source_key: str) -> str:
    """Map one PyTorch Wan 2.2 VAE key to the native MLX module path."""
    parts = source_key.split(".")
    mapped: list[str] = []
    for index, part in enumerate(parts):
        mapped.append(part)
        if (
            part in _SEQUENTIAL_MODULES
            and index + 1 < len(parts)
            and parts[index + 1].isdigit()
        ):
            mapped.append("layers")
    dest = ".".join(mapped)
    if dest.endswith(".gamma"):
        dest = dest[: -len(".gamma")] + ".weight"
    return dest


def _conversion_plan(
    source_shape: tuple[int, ...],
    dest_shape: tuple[int, ...],
    *,
    dest_key: str | None = None,
):
    source_shape = tuple(int(axis) for axis in source_shape)
    dest_shape = tuple(int(axis) for axis in dest_shape)
    if len(dest_shape) == 5:
        if len(source_shape) == 5:
            return ("transpose", (0, 2, 3, 4, 1))
    elif len(dest_shape) == 4:
        if len(source_shape) == 4:
            return ("transpose", (0, 2, 3, 1))
    elif len(dest_shape) == 2:
        if len(source_shape) == 2:
            return ("identity",)
    elif len(dest_shape) == 1:
        if len(source_shape) == 1:
            return ("identity",)
        if (
            (dest_key is None or dest_key.endswith(".weight"))
            and len(source_shape) > 1
            and source_shape[0] == dest_shape[0]
            and all(axis == 1 for axis in source_shape[1:])
        ):
            return ("reshape", dest_shape)
    elif source_shape == dest_shape:
        return ("identity",)
    raise CheckpointError(
        f"vae: cannot convert tensor from shape {source_shape} to {dest_shape}"
    )


def _apply_plan_shape(shape: tuple[int, ...], plan) -> tuple[int, ...]:
    kind = plan[0]
    if kind == "identity":
        return tuple(shape)
    if kind == "transpose":
        return tuple(shape[index] for index in plan[1])
    if kind == "reshape":
        return tuple(plan[1])
    raise CheckpointError(f"vae: unknown conversion plan {kind}")


def _apply_plan_tensor(tensor, plan):
    import mlx.core as mx

    kind = plan[0]
    if kind == "identity":
        return tensor
    if kind == "transpose":
        return mx.transpose(tensor, plan[1])
    if kind == "reshape":
        return tensor.reshape(plan[1])
    raise CheckpointError(f"vae: unknown conversion plan {kind}")


def _expected_parameters(model, ignore: Iterable[str] = ()) -> dict[str, tuple[int, ...]]:
    from mlx.utils import tree_flatten

    expected = {
        name: tuple(value.shape) for name, value in tree_flatten(model.parameters())
    }
    for name in ignore:
        expected.pop(name, None)
    return expected


def map_wan22_vae_shapes(
    inventory: dict[str, tuple[tuple[int, ...], str]],
    model,
    *,
    ignore: Iterable[str] = ("mean", "std"),
) -> dict[str, tuple[int, ...]]:
    """Validate a checkpoint inventory against the destination module shapes."""
    expected = _expected_parameters(model, ignore)
    dest_to_source: dict[str, tuple[str, tuple[int, ...]]] = {}
    mapped: dict[str, tuple[int, ...]] = {}
    for source_key, value in inventory.items():
        if (
            isinstance(value, tuple)
            and len(value) == 2
            and isinstance(value[0], (tuple, list))
        ):
            source_shape = tuple(value[0])
        else:
            source_shape = tuple(value)
        dest_key = map_wan22_vae_key(source_key)
        if dest_key in dest_to_source:
            previous_source, previous_shape = dest_to_source[dest_key]
            raise CheckpointError(
                f"vae: duplicate destination tensor {dest_key} from "
                f"{previous_source} and {source_key} "
                f"(source shapes {previous_shape} and {source_shape}, "
                f"destination shape {expected.get(dest_key)})"
            )
        if dest_key not in expected:
            raise CheckpointError(
                f"vae: unexpected tensor {source_key} -> {dest_key} "
                f"(source shape {source_shape}, destination shape <missing>)"
            )
        dest_shape = expected[dest_key]
        try:
            plan = _conversion_plan(source_shape, dest_shape, dest_key=dest_key)
        except CheckpointError as exc:
            raise CheckpointError(
                f"vae: cannot convert tensor {source_key} -> {dest_key} "
                f"from shape {source_shape} to {dest_shape}"
            ) from exc
        converted_shape = _apply_plan_shape(source_shape, plan)
        if converted_shape != dest_shape:
            raise CheckpointError(
                f"vae: tensor {source_key} -> {dest_key} has shape "
                f"{converted_shape} after conversion, expected {dest_shape} "
                f"(source shape {source_shape})"
            )
        mapped[dest_key] = converted_shape
        dest_to_source[dest_key] = (source_key, source_shape)
    missing = sorted(expected.keys() - mapped.keys())
    if missing:
        name = missing[0]
        raise CheckpointError(
            f"vae: missing tensor {name} (expected shape {expected[name]})"
        )
    return mapped


def map_wan22_vae_weights(
    source_items,
    model,
    *,
    dtype=None,
    ignore: Iterable[str] = ("mean", "std"),
) -> dict[str, object]:
    """Map and convert checkpoint tensors in one pass with strict diagnostics."""
    import mlx.core as mx

    expected = _expected_parameters(model, ignore)
    items = source_items.items() if isinstance(source_items, dict) else source_items
    dest_to_source: dict[str, tuple[str, tuple[int, ...]]] = {}
    mapped: dict[str, object] = {}
    for source_key, tensor in items:
        source_shape = tuple(int(axis) for axis in tensor.shape)
        dest_key = map_wan22_vae_key(source_key)
        if dest_key in dest_to_source:
            previous_source, previous_shape = dest_to_source[dest_key]
            raise CheckpointError(
                f"vae: duplicate destination tensor {dest_key} from "
                f"{previous_source} and {source_key} "
                f"(source shapes {previous_shape} and {source_shape}, "
                f"destination shape {expected.get(dest_key)})"
            )
        if dest_key not in expected:
            raise CheckpointError(
                f"vae: unexpected tensor {source_key} -> {dest_key} "
                f"(source shape {source_shape}, destination shape <missing>)"
            )
        dest_shape = expected[dest_key]
        try:
            plan = _conversion_plan(source_shape, dest_shape, dest_key=dest_key)
        except CheckpointError as exc:
            raise CheckpointError(
                f"vae: cannot convert tensor {source_key} -> {dest_key} "
                f"from shape {source_shape} to {dest_shape}"
            ) from exc
        converted = _apply_plan_tensor(tensor, plan)
        converted_shape = tuple(int(axis) for axis in converted.shape)
        if converted_shape != dest_shape:
            raise CheckpointError(
                f"vae: tensor {source_key} -> {dest_key} has shape "
                f"{converted_shape} after conversion, expected {dest_shape} "
                f"(source shape {source_shape})"
            )
        if dtype is not None and converted.dtype != dtype:
            converted = converted.astype(dtype)
        mx.eval(converted)
        mapped[dest_key] = converted
        dest_to_source[dest_key] = (source_key, source_shape)
    missing = sorted(expected.keys() - mapped.keys())
    if missing:
        name = missing[0]
        raise CheckpointError(
            f"vae: missing tensor {name} (expected shape {expected[name]})"
        )
    return mapped
