"""Read Apple Silicon GPU power and PCIe bandwidth from IOReport without privileges."""

from __future__ import annotations

import ctypes as ct
import threading
import time

_CORE_FOUNDATION = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_IO_REPORT = "/usr/lib/libIOReport.dylib"
_UTF8 = 0x08000100
_ENERGY_GROUP = "Energy Model"
_BANDWIDTH_GROUP = "Bandwidth"
_MEMORY_GROUP = "AMC Stats"
_GPU_ENERGY = "GPU Energy"
_ENERGY_UNITS = {"mJ": 1e3, "uJ": 1e6, "nJ": 1e9}


def watts_from_energy(value: int, unit: str, elapsed: float) -> float | None:
    """Convert an IOReport energy delta into average watts over ``elapsed`` seconds."""
    scale = _ENERGY_UNITS.get(unit)
    if scale is None or elapsed <= 0:
        return None
    return value / scale / elapsed


def _is_pcie_channel(name: str) -> bool:
    return name.startswith("apciec") and name.endswith((" Read BW", " Write BW"))


def _is_gpu_memory_channel(name: str) -> bool:
    return name.startswith("GFX")


class IOReportSampler:
    """Sample GPU power, host PCIe bandwidth, and GPU memory bandwidth from IOReport.

    The sampler keeps one subscription per group and reports deltas between
    consecutive calls, so callers should poll it at a steady cadence. Any
    failure to load the private framework leaves the sampler unavailable and
    ``sample`` returns an empty mapping.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._available = False
        self._previous: dict[str, int] = {}
        self._previous_at: dict[str, float] = {}
        self._subscriptions: dict[str, tuple[int, int]] = {}
        try:
            self._cf = ct.CDLL(_CORE_FOUNDATION)
            self._io = ct.CDLL(_IO_REPORT)
            self._bind()
            self._channels_key = self._cfstring("IOReportChannels")
            for key, group in (
                ("energy", _ENERGY_GROUP),
                ("bandwidth", _BANDWIDTH_GROUP),
                ("memory", _MEMORY_GROUP),
            ):
                subscription = self._subscribe(group)
                if subscription is not None:
                    self._subscriptions[key] = subscription
            self._available = bool(self._subscriptions)
        except (OSError, AttributeError):
            self._available = False

    def _bind(self) -> None:
        cf, io = self._cf, self._io
        cf.CFStringCreateWithCString.restype = ct.c_void_p
        cf.CFStringCreateWithCString.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_uint32]
        cf.CFStringGetCString.restype = ct.c_bool
        cf.CFStringGetCString.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_long, ct.c_uint32]
        cf.CFArrayGetCount.restype = ct.c_long
        cf.CFArrayGetCount.argtypes = [ct.c_void_p]
        cf.CFArrayGetValueAtIndex.restype = ct.c_void_p
        cf.CFArrayGetValueAtIndex.argtypes = [ct.c_void_p, ct.c_long]
        cf.CFDictionaryGetValue.restype = ct.c_void_p
        cf.CFDictionaryGetValue.argtypes = [ct.c_void_p, ct.c_void_p]
        cf.CFRelease.restype = None
        cf.CFRelease.argtypes = [ct.c_void_p]
        io.IOReportCopyChannelsInGroup.restype = ct.c_void_p
        io.IOReportCopyChannelsInGroup.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_uint64, ct.c_uint64, ct.c_uint64,
        ]
        io.IOReportCreateSubscription.restype = ct.c_void_p
        io.IOReportCreateSubscription.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_uint64, ct.c_void_p,
        ]
        io.IOReportCreateSamples.restype = ct.c_void_p
        io.IOReportCreateSamples.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
        io.IOReportCreateSamplesDelta.restype = ct.c_void_p
        io.IOReportCreateSamplesDelta.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
        for name in (
            "IOReportChannelGetGroup", "IOReportChannelGetSubGroup",
            "IOReportChannelGetChannelName", "IOReportChannelGetUnitLabel",
        ):
            function = getattr(io, name)
            function.restype = ct.c_void_p
            function.argtypes = [ct.c_void_p]
        io.IOReportSimpleGetIntegerValue.restype = ct.c_int64
        io.IOReportSimpleGetIntegerValue.argtypes = [ct.c_void_p, ct.c_int32]

    def _cfstring(self, text: str) -> int:
        return self._cf.CFStringCreateWithCString(None, text.encode(), _UTF8)

    def _text(self, reference: int) -> str:
        if not reference:
            return ""
        buffer = ct.create_string_buffer(256)
        if self._cf.CFStringGetCString(reference, buffer, len(buffer), _UTF8):
            return buffer.value.decode(errors="replace")
        return ""

    def _subscribe(self, group: str) -> tuple[int, int] | None:
        channels = self._io.IOReportCopyChannelsInGroup(self._cfstring(group), None, 0, 0, 0)
        if not channels:
            return None
        subscribed = ct.c_void_p()
        subscription = self._io.IOReportCreateSubscription(
            None, channels, ct.byref(subscribed), 0, None,
        )
        if not subscription or not subscribed.value:
            if subscription:
                self._cf.CFRelease(subscription)
            self._cf.CFRelease(channels)
            return None
        return subscription, subscribed.value

    def _delta(self, key: str) -> tuple[int, float] | None:
        subscription, channels = self._subscriptions[key]
        current = self._io.IOReportCreateSamples(subscription, channels, None)
        if not current:
            return None
        now = time.monotonic()
        previous = self._previous.get(key)
        previous_at = self._previous_at.get(key)
        self._previous[key] = current
        self._previous_at[key] = now
        if previous is None or previous_at is None:
            return None
        delta = self._io.IOReportCreateSamplesDelta(previous, current, None)
        self._cf.CFRelease(previous)
        if not delta:
            return None
        return delta, max(now - previous_at, 1e-9)

    def _items(self, delta: int):
        array = self._cf.CFDictionaryGetValue(delta, self._channels_key)
        if not array:
            return
        for index in range(self._cf.CFArrayGetCount(array)):
            yield self._cf.CFArrayGetValueAtIndex(array, index)

    def sample(self) -> dict[str, float]:
        if not self._available:
            return {}
        with self._lock:
            result: dict[str, float] = {}
            if "energy" in self._subscriptions:
                delta = self._delta("energy")
                if delta is not None:
                    reference, elapsed = delta
                    try:
                        for item in self._items(reference):
                            name = self._text(self._io.IOReportChannelGetChannelName(item))
                            if name == _GPU_ENERGY:
                                watts = watts_from_energy(
                                    self._io.IOReportSimpleGetIntegerValue(item, 0),
                                    self._text(self._io.IOReportChannelGetUnitLabel(item)),
                                    elapsed,
                                )
                                if watts is not None:
                                    result["power_w"] = watts
                                break
                    finally:
                        self._cf.CFRelease(reference)
            if "bandwidth" in self._subscriptions:
                delta = self._delta("bandwidth")
                if delta is not None:
                    reference, elapsed = delta
                    try:
                        total = sum(
                            self._io.IOReportSimpleGetIntegerValue(item, 0)
                            for item in self._items(reference)
                            if _is_pcie_channel(
                                self._text(self._io.IOReportChannelGetChannelName(item))
                            )
                        )
                        result["pcie_gbps"] = total * 1024 * 1024 / elapsed / 1e9
                    finally:
                        self._cf.CFRelease(reference)
            if "memory" in self._subscriptions:
                delta = self._delta("memory")
                if delta is not None:
                    reference, elapsed = delta
                    try:
                        total = sum(
                            self._io.IOReportSimpleGetIntegerValue(item, 0)
                            for item in self._items(reference)
                            if _is_gpu_memory_channel(
                                self._text(self._io.IOReportChannelGetChannelName(item))
                            )
                        )
                        result["memory_gbps"] = total / elapsed / 1e9
                    finally:
                        self._cf.CFRelease(reference)
            return result

    def close(self) -> None:
        if not hasattr(self, "_cf"):
            return
        with self._lock:
            for previous in self._previous.values():
                self._cf.CFRelease(previous)
            self._previous.clear()
            for subscription, channels in self._subscriptions.values():
                self._cf.CFRelease(subscription)
                self._cf.CFRelease(channels)
            self._subscriptions.clear()
            self._available = False
