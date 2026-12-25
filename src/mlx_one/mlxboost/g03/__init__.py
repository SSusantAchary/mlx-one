"""Separate default-off G03 GEMV milestone. Import never initializes MLX."""

from __future__ import annotations

from .schemas import G03Config

__all__ = ["G03Config", "gemv", "experimental_gemv", "adapt_model"]


def reference_gemv(x, weight, scales, biases, *, bits, group_size, mode="affine", stream=None):
    import mlx.core as mx

    return mx.quantized_matmul(
        x,
        weight,
        scales=scales,
        biases=biases,
        transpose=True,
        bits=bits,
        group_size=group_size,
        mode=mode,
        stream=stream,
    )


def request_for(
    x,
    weight,
    scales,
    biases,
    *,
    bits,
    group_size,
    mode="affine",
    stream=None,
    module=None,
    model_architecture=None,
    model_identity=None,
    context_tokens=None,
    output_tokens=None,
):
    import platform

    import mlx.core as mx

    from mlx_one.mlxboost.native.capabilities import distribution_version, load_extension

    from .schemas import OPERATIONS, GemvRequest

    module = load_extension() if module is None else module
    if not hasattr(module, "quantized_gemv"):
        from mlx_one.mlxboost.native.schemas import NativeKernelUnavailable

        raise NativeKernelUnavailable("g03_kernel_unavailable")
    arrays = (x, weight, scales, biases)
    layouts = [module.layout(t) for t in arrays]
    device = stream.device if isinstance(stream, mx.Stream) else stream
    device = mx.default_device() if device is None else device
    info = mx.device_info()
    names = [str(a.dtype).rsplit(".", 1)[-1] for a in arrays]
    return GemvRequest(
        operation=OPERATIONS.get(bits, "unsupported"),
        bits=bits,
        group_size=group_size,
        shape=tuple(x.shape),
        weight_shape=tuple(weight.shape),
        scales_shape=tuple(scales.shape),
        biases_shape=tuple(biases.shape),
        strides=tuple(layouts[0]["strides"]),
        weight_strides=tuple(layouts[1]["strides"]),
        scales_strides=tuple(layouts[2]["strides"]),
        biases_strides=tuple(layouts[3]["strides"]),
        dtype=names[0],
        weight_dtype=names[1],
        scales_dtype=names[2],
        biases_dtype=names[3],
        encoding="mlx_affine_uint32" if mode == "affine" else mode,
        layout="row_contiguous" if all(v["row_contiguous"] for v in layouts) else "strided",
        chip=info.get("device_name", "unknown"),
        gpu_architecture=info.get("architecture", "unknown"),
        os_version=platform.mac_ver()[0],
        mlx_version=distribution_version("mlx"),
        mlx_metal_version=distribution_version("mlx-metal"),
        mlx_build_sha256=module.mlx_build_sha256,
        stream_device="gpu" if device == mx.gpu else "cpu",
        model_architecture=model_architecture,
        model_identity=model_identity,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
    )


def experimental_gemv(
    x, weight, scales, biases, *, bits, group_size, enabled=False, threadgroup_size=128, stream=None
):
    from mlx_one.mlxboost.native.capabilities import load_extension
    from mlx_one.mlxboost.native.schemas import NativeKernelUnavailable

    if enabled is not True:
        raise NativeKernelUnavailable("experimental_opt_in_required")
    return load_extension().quantized_gemv(
        x,
        weight,
        scales,
        biases,
        bits=bits,
        group_size=group_size,
        threadgroup_size=threadgroup_size,
        stream=stream,
    )


def gemv(
    x,
    weight,
    scales,
    biases,
    *,
    bits,
    group_size,
    mode="affine",
    config=None,
    registry=None,
    stream=None,
    return_decision=False,
):
    from mlx_one.mlxboost.native.capabilities import load_extension
    from mlx_one.mlxboost.native.schemas import DispatchDecision, NativeKernelUnavailable

    from .dispatch import choose_gemv

    config = G03Config.from_env() if config is None else config
    decision = DispatchDecision(
        "mlx_reference",
        "g03_disabled",
        "g03_disabled",
        required_flags=("MLX_ONE_G03=1",),
        scope="g03_operator",
    )
    if config.enabled:
        try:
            if mode != "affine" or scales is None or biases is None:
                raise NativeKernelUnavailable("unsupported_quantization")
            module = load_extension()
            request = request_for(
                x,
                weight,
                scales,
                biases,
                bits=bits,
                group_size=group_size,
                mode=mode,
                stream=stream,
                module=module,
            )
            decision = choose_gemv(request, config, registry)
        except NativeKernelUnavailable as exc:
            if config.strict:
                raise
            decision = DispatchDecision(
                "mlx_reference",
                exc.reason,
                exc.reason,
                required_flags=("MLX_ONE_G03=1",),
                scope="g03_operator",
            )
    if decision.backend == "mlxboost_native":
        result = module.quantized_gemv(
            x,
            weight,
            scales,
            biases,
            bits=bits,
            group_size=group_size,
            threadgroup_size=decision.threadgroup_size,
            stream=stream,
        )
    else:
        result = reference_gemv(
            x, weight, scales, biases, bits=bits, group_size=group_size, mode=mode, stream=stream
        )
    return (result, decision) if return_decision else result


def adapt_model(*args, **kwargs):
    from .adapters import adapt_model as implementation

    return implementation(*args, **kwargs)
