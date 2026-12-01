"""Memory helpers for a 1 GB board: how much is free, give freed memory back, peak use.

The H618 boards have 1 GB, and swap is usually a file on an SD card. A training search that
copies a model several times can push the board into swap or the kernel's out-of-memory killer
(the process just disappears, exit -9). These helpers let the code ask first and clean up after.
All of them work without root and return None / do nothing where /proc is not available.
"""
import ctypes
import gc
import os

__all__ = ["available", "release", "peak_reset", "peak_since", "tensors_bytes"]

_libc = None


def _meminfo(key):
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def available():
    """Bytes the kernel says a program can still use without swapping (MemAvailable), or None."""
    return _meminfo("MemAvailable")


def release():
    """Collect garbage, then hand freed heap memory back to the kernel.

    glibc keeps freed blocks of a big process, so MemAvailable stays low after a model copy is
    deleted. malloc_trim(0) returns them. Returns the bytes it gained (None if unknown)."""
    global _libc
    before = available()
    gc.collect()
    try:
        if _libc is None:
            _libc = ctypes.CDLL("libc.so.6")
        _libc.malloc_trim(0)
    except (OSError, AttributeError):
        return None
    after = available()
    return None if before is None or after is None else after - before


def _status(key):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def peak_reset():
    """Start measuring peak resident memory from now. Returns the current resident size."""
    try:
        with open("/proc/self/clear_refs", "w") as f:       # "5" resets VmHWM (Linux >= 4.0)
            f.write("5")
    except OSError:
        return None
    return _status("VmRSS")


def peak_since(start):
    """Peak resident memory above `start` (from peak_reset()), or None."""
    peak = _status("VmHWM")
    return None if peak is None or start is None else max(0, peak - start)


def tensors_bytes(obj):
    """Bytes of all tensors in a module / tensor / nested batch (parameters and buffers for modules)."""
    import torch
    if isinstance(obj, torch.nn.Module):
        return sum(t.numel() * t.element_size()
                   for t in list(obj.parameters()) + list(obj.buffers()))
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(tensors_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensors_bytes(v) for v in obj)
    return 0

