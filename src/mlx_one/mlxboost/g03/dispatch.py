"""G03 dispatch is independent of Phase 0 demo and model support statuses."""

from mlx_one.mlxboost.native.capabilities import native_status
from mlx_one.mlxboost.native.schemas import DispatchDecision, NativeKernelUnavailable

from .schemas import G03Config


def choose_gemv(request, config=None, registry=None, *, status_provider=native_status):
    config = G03Config.from_env() if config is None else config

    def fallback(reason):
        if config.enabled and config.strict:
            raise NativeKernelUnavailable(reason)
        return DispatchDecision(
            "mlx_reference", reason, reason, required_flags=("MLX_ONE_G03=1",), scope="g03_operator"
        )

    if not config.enabled:
        return fallback("g03_disabled")
    reason = request.capability_failure()
    if reason:
        return fallback(reason)
    status = status_provider()
    if not status.get("loadable"):
        return fallback(status.get("reason", "extension_unavailable"))
    if status.get("mlx_build_sha256") != request.mlx_build_sha256:
        return fallback("mlx_version_mismatch")
    if config.experimental:
        return DispatchDecision(
            "mlxboost_native",
            "experimental_requested",
            threadgroup_size=config.threadgroup_size,
            required_flags=("MLX_ONE_G03=1", "explicit_experimental_config"),
            scope="g03_experimental_no_qualification",
        )
    if registry is None:
        return fallback("missing_evidence")
    candidate, reason = registry.match_exact(request, status=status)
    if candidate is None:
        return fallback(reason)
    return DispatchDecision(
        "mlxboost_native",
        "qualified_exact_match",
        candidate_id=candidate["candidate_id"],
        qualification_artifact=candidate["evidence_sha256"],
        threadgroup_size=candidate["threadgroup_size"],
        required_flags=("MLX_ONE_G03=1",),
        scope="g03_qualified_exact_scope",
    )
