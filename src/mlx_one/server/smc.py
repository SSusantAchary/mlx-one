"""Optional read-only Apple SMC GPU temperature sampling."""

import ctypes as ct
import struct
from functools import lru_cache


class _Message(ct.Structure):
    # AppleSMC's 80-byte selector-2 message uses native C alignment.
    _fields_ = [
        ("key", ct.c_uint32), ("version_and_limits", ct.c_ubyte * 24),
        ("size", ct.c_uint32), ("kind", ct.c_uint32),
        ("attributes_and_padding", ct.c_ubyte * 4),
        ("result", ct.c_ubyte), ("status", ct.c_ubyte), ("command", ct.c_ubyte),
        ("argument", ct.c_uint32), ("data", ct.c_ubyte * 32),
    ]


@lru_cache(maxsize=1)
def _iokit():
    try:
        kit = ct.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        system = ct.CDLL("/usr/lib/libSystem.B.dylib")
        task = ct.c_uint32.in_dll(system, "mach_task_self_").value
        uint, ptr, size = ct.c_uint32, ct.c_void_p, ct.c_size_t
        for name, args, result in (
            ("IOServiceMatching", (ct.c_char_p,), ptr),
            ("IOServiceGetMatchingService", (uint, ptr), uint),
            ("IOServiceOpen", (uint, uint, uint, ct.POINTER(uint)), ct.c_int),
            ("IOObjectRelease", (uint,), ct.c_int),
            ("IOServiceClose", (uint,), ct.c_int),
            ("IOConnectCallStructMethod", (uint, uint, ptr, size, ptr, ct.POINTER(size)), ct.c_int),
        ):
            function = getattr(kit, name)
            function.argtypes, function.restype = args, result
        return kit, task
    except (AttributeError, OSError, ValueError):
        return None


def _read(kit, connection, request):
    reply = _Message()
    length = ct.c_size_t(ct.sizeof(reply))
    error = kit.IOConnectCallStructMethod(
        connection, 2, ct.byref(request), ct.sizeof(request), ct.byref(reply), ct.byref(length),
    )
    return reply if not error and not reply.result and length.value == ct.sizeof(reply) else None


def gpu_temperature() -> float | None:
    native = _iokit()
    if native is None:
        return None
    kit, task = native
    matching = kit.IOServiceMatching(b"AppleSMC")
    service = kit.IOServiceGetMatchingService(0, matching) if matching else 0
    if not service:
        return None
    connection = ct.c_uint32()
    try:
        error = kit.IOServiceOpen(service, task, 0, ct.byref(connection))
    finally:
        kit.IOObjectRelease(service)
    if error:
        return None
    temperatures = []
    try:
        # Probe known Apple Silicon GPU sensors. Unsupported keys are ignored.
        for suffix in ("05", "0D", "0G", "0H", "0K", "0L", "0T", "0U", "0d", "0e", "0f",
                       "0j", "0k", "1U", "1k"):
            key = int.from_bytes(f"Tg{suffix}".encode(), "big")
            info = _read(kit, connection, _Message(key=key, command=9))  # Read key info.
            if info is None or info.kind != int.from_bytes(b"flt ", "big") or info.size != 4:
                continue
            sample = _read(kit, connection, _Message(key=key, size=4, command=5))  # Read key.
            if sample is not None:
                degrees, = struct.unpack_from("<f", bytes(sample.data))
                if 15 <= degrees <= 120:
                    temperatures.append(degrees)
    finally:
        kit.IOServiceClose(connection)
    return max(temperatures, default=None)
