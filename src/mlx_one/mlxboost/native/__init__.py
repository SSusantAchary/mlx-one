"""Optional Phase 0 demo. Import is backend-free; models are never patched."""

from __future__ import annotations

from .capabilities import native_status
from .schemas import NativeConfig, NativeKernelUnavailable

__all__ = [
    "axpby",
    "experimental_axpby",
    "sample_token",
    "residual_rms_norm",
    "experimental_residual_rms_norm",
    "reference_residual_rms_norm",
    "residual_rms_norm_pair",
    "experimental_residual_rms_norm_pair",
    "reference_residual_rms_norm_pair",
    "native_status",
    "NativeConfig",
    "NativeKernelUnavailable",
]

_EXTENSION = None
_EXTENSION_FAILED = False


def _extension():
    """Load once per process; provenance hashing is not a per-token cost."""
    global _EXTENSION
    if _EXTENSION is None:
        from .capabilities import load_extension

        _EXTENSION = load_extension()
    return _EXTENSION


def _extension_or_none():
    """Return the loaded extension, or None when the opt-in backend is unavailable."""
    global _EXTENSION_FAILED
    if _EXTENSION_FAILED:
        return None
    try:
        return _extension()
    except NativeKernelUnavailable:
        _EXTENSION_FAILED = True
        return None


def _reset_extension_cache():
    """Test hook: forget a cached load or failure so availability can be re-probed."""
    global _EXTENSION, _EXTENSION_FAILED
    _EXTENSION = None
    _EXTENSION_FAILED = False


def sample_token(probabilities, options, randomizer):
    """Opt-in native top-k/top-p sampler.

    Returns the selected token ID, or ``None`` when the native backend is
    unavailable. The uniform draw is taken only after availability is known so
    a fallback leaves the seeded RNG state untouched.
    """
    import sys

    module = _extension_or_none()
    if module is None:
        return None
    top_k = options.top_k or 0
    if top_k > 0:
        # The reference path accepts arbitrary Python ints; clamp before the
        # C++ int conversion so huge values behave like "no truncation".
        top_k = min(top_k, int(probabilities.shape[-1]))
    draw = randomizer.random()
    return int(
        module.sample_top_k_top_p(
            probabilities,
            top_k,
            options.top_p,
            draw,
            sys.version_info >= (3, 12),
        )
    )


def reference_axpby(x, y, alpha=1.0, beta=1.0, *, stream=None):
    import mlx.core as mx

    # Explicit same-dtype scalars and separate products specify FP16 rounding.
    return mx.add(
        mx.multiply(x, mx.array(alpha, dtype=x.dtype), stream=stream),
        mx.multiply(y, mx.array(beta, dtype=y.dtype), stream=stream),
        stream=stream,
    )


def experimental_axpby(
    x, y, alpha=1.0, beta=1.0, *, enabled=False, threadgroup_size=128, stream=None
):
    """Explicit isolated developer call, always EXPERIMENTAL and inference-only."""
    if enabled is not True:
        raise NativeKernelUnavailable("experimental_opt_in_required")
    return _extension().axpby(
        x, y, alpha, beta, threadgroup_size=threadgroup_size, stream=stream
    )


def reference_residual_rms_norm(x, residual, weight, eps=1e-5, *, stream=None):
    """Shipped MLX route: separate residual add, then RMSNorm on the last axis."""
    import mlx.core as mx

    return mx.fast.rms_norm(mx.add(x, residual, stream=stream), weight, eps, stream=stream)


def experimental_residual_rms_norm(
    x, residual, weight, eps=1e-5, *, enabled=False, threadgroup_size=128, stream=None
):
    """Explicit isolated developer call, always EXPERIMENTAL and inference-only."""
    if enabled is not True:
        raise NativeKernelUnavailable("experimental_opt_in_required")
    return _extension().residual_rms_norm(
        x, residual, weight, eps, threadgroup_size=threadgroup_size, stream=stream
    )


def residual_rms_norm(
    x, residual, weight, eps=1e-5, *, enabled=None, threadgroup_size=128, stream=None
):
    """Opt-in fused residual add + RMSNorm with a reference fallback.

    ``enabled`` defaults to ``MLX_ONE_METAL_RESIDUAL_RMSNORM=1``. Any unavailable
    backend or unsupported input falls back to the shipped MLX route. Lazy
    layouts use MLX's contiguous operation before native dispatch.
    """
    import os

    if enabled is None:
        enabled = os.environ.get("MLX_ONE_METAL_RESIDUAL_RMSNORM", "0") == "1"
    if not enabled:
        return reference_residual_rms_norm(x, residual, weight, eps, stream=stream)
    try:
        return experimental_residual_rms_norm(
            x,
            residual,
            weight,
            eps,
            enabled=True,
            threadgroup_size=threadgroup_size,
            stream=stream,
        )
    except (NativeKernelUnavailable, ValueError):
        return reference_residual_rms_norm(x, residual, weight, eps, stream=stream)


def reference_residual_rms_norm_pair(x, residual, weight, eps=1e-5, *, stream=None):
    """Shipped MLX route: rounded residual sum plus RMSNorm of that sum."""
    import mlx.core as mx

    summed = mx.add(x, residual, stream=stream)
    return summed, mx.fast.rms_norm(summed, weight, eps, stream=stream)


def experimental_residual_rms_norm_pair(
    x,
    residual,
    weight,
    eps=1e-5,
    *,
    enabled=False,
    threadgroup_size=128,
    stream=None,
    trace=None,
):
    """Explicit isolated developer call, always EXPERIMENTAL and inference-only."""
    if enabled is not True:
        raise NativeKernelUnavailable("experimental_opt_in_required")
    return _extension().residual_rms_norm_pair(
        x,
        residual,
        weight,
        eps,
        threadgroup_size=threadgroup_size,
        stream=stream,
        trace=trace,
    )


def residual_rms_norm_pair(
    x,
    residual,
    weight,
    eps=1e-5,
    *,
    enabled=None,
    threadgroup_size=128,
    stream=None,
    trace=None,
):
    """Opt-in two-output residual add + RMSNorm with a reference fallback.

    Returns ``(rounded_residual_sum, normalized_output)``. ``enabled`` defaults
    to ``MLX_ONE_METAL_RESIDUAL_RMSNORM=1``. Unsupported shapes, dtypes, layouts,
    or an unavailable backend fall back to the shipped MLX route. Lazy layouts
    use MLX's contiguous operation before native dispatch.
    """
    import os

    if enabled is None:
        enabled = os.environ.get("MLX_ONE_METAL_RESIDUAL_RMSNORM", "0") == "1"
    if not enabled:
        return reference_residual_rms_norm_pair(x, residual, weight, eps, stream=stream)
    try:
        return experimental_residual_rms_norm_pair(
            x,
            residual,
            weight,
            eps,
            enabled=True,
            threadgroup_size=threadgroup_size,
            stream=stream,
            trace=trace,
        )
    except (NativeKernelUnavailable, ValueError):
        return reference_residual_rms_norm_pair(x, residual, weight, eps, stream=stream)


def request_for(x, y, alpha=1.0, beta=1.0, *, stream=None):
    import platform

    import mlx.core as mx

    from .capabilities import distribution_version, load_extension, mlx_build_sha256
    from .schemas import KernelRequest

    if x.shape != y.shape:
        raise NativeKernelUnavailable("unsupported_shape")
    if x.dtype != y.dtype:
        raise NativeKernelUnavailable("unsupported_dtype")
    module = load_extension()
    layouts = [module.layout(t) for t in (x, y)]
    info = mx.device_info()
    # CPU stream selection is rejected in C++ too; no stream identity/pointers in evidence.
    device = stream.device if isinstance(stream, mx.Stream) else stream
    device = mx.default_device() if device is None else device
    return KernelRequest(
        chip=info.get("device_name", "unknown"),
        gpu_architecture=info.get("architecture", "unknown"),
        os_version=platform.mac_ver()[0],
        mlx_version=distribution_version("mlx"),
        mlx_metal_version=distribution_version("mlx-metal"),
        mlx_build_sha256=mlx_build_sha256(),
        dtype=str(x.dtype).split(".")[-1],
        shape=tuple(x.shape),
        strides=tuple(layouts[0]["strides"]),
        layout="row_contiguous" if all(d["row_contiguous"] for d in layouts) else "strided",
        stream_device="gpu" if device == mx.gpu else "cpu",
        alpha=float(alpha),
        beta=float(beta),
    )


def axpby(
    x, y, alpha=1.0, beta=1.0, *, config=None, registry=None, stream=None, return_decision=False
):
    """Safe demonstration dispatch. Default OFF; an unapproved tuner run cannot enable it."""
    from .dispatcher import choose
    from .schemas import DispatchDecision, KernelRequest

    config = NativeConfig.from_env() if config is None else config
    if not config.enabled:
        decision = choose(KernelRequest(), config)
    else:
        try:
            request = request_for(x, y, alpha, beta, stream=stream)
            decision = choose(request, config, registry)
        except NativeKernelUnavailable as exc:
            if config.strict:
                raise
            decision = DispatchDecision("mlx_reference", exc.reason, fallback_reason=exc.reason)
    if decision.backend == "mlxboost_native":
        result = experimental_axpby(
            x,
            y,
            alpha,
            beta,
            enabled=True,
            threadgroup_size=decision.threadgroup_size,
            stream=stream,
        )
    else:
        result = reference_axpby(x, y, alpha, beta, stream=stream)
    return (result, decision) if return_decision else result
