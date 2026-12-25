"""Scoped instance adapters; original modules, arrays and APIs are restored on exit."""

from __future__ import annotations

import math
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from mlx_one.mlxboost.native.capabilities import binary_sha256, load_extension
from mlx_one.mlxboost.native.schemas import NativeKernelUnavailable

from . import request_for
from .dispatch import choose_gemv
from .schemas import G03Config, geometry_key


class Session:
    def __init__(
        self,
        config,
        registry,
        architecture,
        identity,
        plan=None,
        context_tokens=None,
        output_tokens=None,
    ):
        self.config = config
        self.registry = registry
        self.architecture = architecture
        self.identity = identity
        self.context_tokens, self.output_tokens = context_tokens, output_tokens
        self.decisions = Counter()
        self.calls = Counter()
        self.layer_calls = Counter()
        self.traces = []
        # Pin and verify the loaded implementation once for this inference scope.
        # There is no process-wide dispatch cache and no per-token binary hashing.
        self.module = load_extension()
        if not hasattr(self.module, "quantized_gemv"):
            raise NativeKernelUnavailable("g03_kernel_unavailable")
        self.status = dict(
            loadable=True,
            implementation_sha256=self.module.implementation_sha256,
            mlx_build_sha256=self.module.mlx_build_sha256,
            binary_sha256=binary_sha256(),
        )
        self.native_layers = 0
        self.plan = None
        if plan is not None:
            info = mx.device_info()
            import platform

            if (
                not config.experimental
                or plan.get("model_identity") != identity
                or plan.get("chip") != info.get("device_name")
                or plan.get("gpu_architecture") != info.get("architecture")
                or plan.get("os_version") != platform.mac_ver()[0]
                or any(
                    plan.get(k) != self.status[k]
                    for k in ("implementation_sha256", "binary_sha256")
                )
            ):
                raise NativeKernelUnavailable("stale_experimental_plan")
            self.plan = dict(plan["choices"])
            if any(type(t) is not int or t not in (64, 128, 256) for t in self.plan.values()):
                raise NativeKernelUnavailable("invalid_experimental_plan")

    def prepare(self, layer):
        if (
            getattr(layer, "mode", None) != "affine"
            or layer.bits not in {4, 8}
            or layer.group_size not in {32, 64, 128}
            or "biases" not in layer
            or layer.scales.dtype not in {mx.float16, mx.bfloat16}
        ):
            self.decisions["unsupported_quantization"] += 1
            return None
        width = layer.weight.shape[-1] * (32 // layer.bits)
        # Canonical B1-vector shape; leading singleton axes do not change computation.
        # Allocate only the tiny vector used for admission, never dequantized weights.
        x = mx.zeros((1, width), dtype=layer.scales.dtype)
        request = request_for(
            x,
            layer.weight,
            layer.scales,
            layer.biases,
            bits=layer.bits,
            group_size=layer.group_size,
            module=self.module,
            model_architecture=self.architecture,
            model_identity=self.identity,
            context_tokens=self.context_tokens,
            output_tokens=self.output_tokens,
        )
        config = self.config
        if self.plan is not None:
            threads = self.plan.get(geometry_key(request))
            if threads is None:
                self.decisions["kernel_performance_blocked"] += 1
                return None
            config = replace(config, threadgroup_size=threads)
        decision = choose_gemv(request, config, self.registry, status_provider=lambda: self.status)
        self.decisions[decision.reason] += 1
        if decision.backend != "mlxboost_native":
            return None
        self.native_layers += 1
        return decision.threadgroup_size

    def compute(self, layer, x, threads):
        self.layer_calls[(layer._g03_name, "total")] += 1
        if (
            not x.shape
            or math.prod(x.shape[:-1]) != 1
            or x.dtype != layer.scales.dtype
            or not self.module.layout(x)["row_contiguous"]
        ):
            self.calls["mlx_reference_shape_dtype_layout"] += 1
            self.layer_calls[(layer._g03_name, "stock")] += 1
            return None
        result = self.module.quantized_gemv(
            x,
            layer.weight,
            layer.scales,
            layer.biases,
            bits=layer.bits,
            group_size=layer.group_size,
            threadgroup_size=threads,
            trace=layer._g03_trace,
        )
        self.calls[f"quantized_gemv_q{layer.bits}"] += 1
        return result

    def report(self):
        materialized = Counter()
        layers = []
        for name, bits, trace in self.traces:
            count = trace.dispatches
            materialized[f"quantized_gemv_q{bits}"] += count
            layers.append(
                dict(
                    layer=name,
                    bits=bits,
                    materialized_native_dispatches=count,
                    total_calls=self.layer_calls[(name, "total")],
                    stock_calls=self.layer_calls[(name, "stock")],
                )
            )
        return dict(
            native_layers=self.native_layers,
            eligibility=dict(self.decisions),
            dispatch_calls=dict(materialized),
            counter_scope="materialized_encoding_after_synchronization",
            construction_calls=dict(self.calls),
            layers=layers,
            experimental=self.config.experimental,
            model_identity=self.identity,
            approved_for_runtime=not self.config.experimental and self.native_layers > 0,
        )


class G03Linear(nn.QuantizedLinear):
    def __call__(self, x):
        result = self._g03_session.compute(self, x, self._g03_threads)
        if result is None:
            return super().__call__(x)
        return result + self.bias if "bias" in self else result


class G03Embedding(nn.QuantizedEmbedding):
    def as_linear(self, x):
        result = self._g03_session.compute(self, x, self._g03_threads)
        return super().as_linear(x) if result is None else result


def _copy_module(original, cls, session, threads, name):
    # Clone the module container without its allocating constructor. Tensor
    # objects and public parameter names remain identical; dtype/update APIs work.
    result = cls.__new__(cls)
    dict.__init__(result, original)
    result.__dict__.update(original.__dict__)
    result._g03_session = session
    result._g03_threads = threads
    result._g03_name = name
    result._g03_trace = session.module.GemvTrace()
    session.traces.append((name, result.bits, result._g03_trace))
    return result


@contextmanager
def adapt_model(
    model,
    *,
    config=None,
    registry=None,
    architecture=None,
    model_identity=None,
    experimental_plan=None,
    context_tokens=None,
    output_tokens=None,
):
    """Install before inference; exit after all forwards join. Never patch nn globally.

    Production selection requires an exact approved model-scope manifest. The
    benchmark-only experimental config is explicit and never authorizes rollout.
    """
    config = G03Config.from_env() if config is None else config
    if not config.enabled:
        yield dict(native_layers=0, reason="g03_disabled")
        return
    if not config.experimental and registry is None:
        if config.strict:
            raise NativeKernelUnavailable("missing_evidence")
        yield dict(native_layers=0, reason="missing_evidence")
        return
    if not architecture or not model_identity:
        raise NativeKernelUnavailable("missing_model_identity")
    try:
        session = Session(
            config,
            registry,
            architecture,
            model_identity,
            experimental_plan,
            context_tokens,
            output_tokens,
        )
    except NativeKernelUnavailable as exc:
        if config.strict:
            raise
        yield dict(native_layers=0, reason=exc.reason)
        return
    replacements, originals = [], []
    for path, layer in model.named_modules():
        if not path or isinstance(layer, (G03Linear, G03Embedding)):
            continue
        cls = (
            G03Linear
            if isinstance(layer, nn.QuantizedLinear)
            else (G03Embedding if isinstance(layer, nn.QuantizedEmbedding) else None)
        )
        if cls is None:
            continue
        threads = session.prepare(layer)
        if threads is not None:
            replacements.append((path, _copy_module(layer, cls, session, threads, path)))
            originals.append((path, layer))
    try:
        model.update_modules(tree_unflatten(replacements))
        yield session
    finally:
        model.update_modules(tree_unflatten(originals))
