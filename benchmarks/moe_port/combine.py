# Portions Copyright (c) 2026 Hunter Bown, MIT. See NOTICE.txt.
"""Isolated, default-off B1 combine experiment; never registered with a model.

Adapted from ZMLX moe.py at d8cd0d88d4299ca6821d706f9d5b4a3520d688f5.
Round both products and additions to T, matching the pinned MLX small-column
reduction used by this same-dtype K4 expression.
Routing, selection order, normalization and expert computation remain stock.
"""

from collections import Counter
from functools import lru_cache
from math import prod

import mlx.core as mx

from mlx_one.mlxboost.native.capabilities import distribution_version
from mlx_one.mlxboost.native.schemas import DispatchDecision, NativeConfig

SOURCE = r"""
    #pragma clang fp contract(off)
    uint d = thread_position_in_grid.x;
    uint D = experts_shape[experts_ndim - 1];
    if (d >= D) return;
    T acc = T(0);
    for (uint i = 0; i < 4; ++i) {
        long e_loc = long(i) * experts_strides[experts_ndim - 2]
                   + long(d) * experts_strides[experts_ndim - 1];
        long w_loc = long(i) * weights_strides[weights_ndim - 1];
        T product = T(float(experts[e_loc]) * float(weights[w_loc]));
        acc = T(float(acc) + float(product));
    }
    out[d] = T(acc);
    if (d == 0) execution_marker[0] = 1u;
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="mlxboost_experimental_moe_combine_k4",
        input_names=["experts", "weights"],
        output_names=["out", "execution_marker"],
        source=SOURCE,
        ensure_row_contiguous=False,
    )


def reference(experts, weights, *, stream=None):
    weighted = mx.multiply(experts, weights[..., None], stream=stream)
    return mx.sum(weighted, axis=-2, stream=stream)


class CombinePrototype:
    """Reversible per-instance operation wrapper, not a model adapter or registry.

    Only synthetic K4/B1 FP16/BF16 on the measured M4 are admitted. Strided
    inputs use their actual strides without copies. Read the GPU-written markers
    explicitly AFTER evaluating outputs; graph construction is never a dispatch.
    No model identity is approved and no production feature flag is introduced.
    """

    def __init__(self, *, enabled=False):
        self.config = NativeConfig(enabled=enabled)
        self.closed = False
        self.calls = Counter()
        self.dispatches = 0
        self._markers = []
        self._device_ok = None
        self.last_decision = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.closed = True
        self._markers.clear()  # Discard unevaluated graphs without forcing work.

    def read_markers_after_eval(self):
        """Call only at an explicit eval/synchronize boundary, outside timing."""
        for marker in self._markers:
            self.dispatches += int(marker.item() == 1)
        self._markers.clear()
        return self.dispatches

    def __call__(self, experts, weights, *, stream=None):
        reason = self._fallback_reason(experts, weights, stream)
        if reason:
            self.calls[reason] += 1
            self.last_decision = DispatchDecision(
                "mlx_reference",
                reason,
                fallback_reason=reason,
                scope="isolated_moe_combine_no_model_qualification",
            )
            return reference(experts, weights, stream=stream)
        out, marker = _kernel()(
            inputs=[experts, weights],
            template=[("T", experts.dtype)],
            grid=(experts.shape[-1], 1, 1),
            threadgroup=(min(experts.shape[-1], 256), 1, 1),
            output_shapes=[(*weights.shape[:-1], experts.shape[-1]), (1,)],
            output_dtypes=[experts.dtype, mx.uint32],
            stream=stream,
        )
        self._markers.append(marker)
        self.calls["experimental_graph"] += 1
        self.last_decision = DispatchDecision(
            "mlxboost_native",
            "experimental_operator_only",
            required_flags=("explicit CombinePrototype(enabled=True)",),
            scope="isolated_moe_combine_no_model_qualification",
        )
        return out

    def _fallback_reason(self, experts, weights, stream):
        if not self.config.enabled or self.closed:
            return "prototype_disabled"
        if (
            experts.ndim not in (3, 4)
            or weights.shape != experts.shape[:-1]
            or experts.shape[-2] != 4
            or prod(experts.shape[:-2]) != 1
            or not 1 <= experts.shape[-1] <= 4096
        ):
            return "unsupported_shape"
        if experts.dtype not in (mx.float16, mx.bfloat16) or weights.dtype != experts.dtype:
            return "unsupported_dtype"
        device = stream.device if isinstance(stream, mx.Stream) else stream
        if (mx.default_device() if device is None else device) != mx.gpu:
            return "unsupported_stream"
        if self._device_ok is None:
            self._device_ok = (
                distribution_version("mlx") == distribution_version("mlx-metal") == "0.32.2"
                and mx.metal.is_available()
                and mx.device_info().get("device_name") == "Apple M4"
                and mx.device_info().get("architecture") == "applegpu_g16g"
            )
        if not self._device_ok:
            return "unsupported_backend"
        if len(self._markers) >= 64:
            return "trace_capacity"  # Bounded instrumentation, no unbounded retention.
        return None
