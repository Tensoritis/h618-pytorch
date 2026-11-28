"""ctypes bindings for libh618_neon, the CPU kernel library.

The library is optional at import time: when it cannot be built or loaded, every op falls
back to torch. Set H618_NEON_LIB to point at a prebuilt copy.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import threading


_HERE = os.path.dirname(os.path.abspath(__file__))
_LIBNAMES = ("libh618_neon.so", "libh618_neon.dylib", "h618_neon.dll")
_CANDIDATES = [os.environ.get("H618_NEON_LIB", "")]
for _n in _LIBNAMES:
    _CANDIDATES.append(os.path.join(_HERE, _n))
    _CANDIDATES.append(os.path.join(_HERE, "..", "csrc", _n))

# storage precision of the A and B operands (see csrc/h618_neon.h); accumulation is float32
PRECISIONS = {"f32": 0, "f16": 1, "bf16": 2}

OK, ERR_INVAL, ERR_NOMEM, ERR_STATE = 0, -1, -2, -3


class H618NoMemory(RuntimeError):
    """H618_ERR_NOMEM: out of memory, or a packed weight does not fit the cache budget."""


def default_threads():
    """H618_THREADS, else every CPU this process may run on (so `taskset` is respected)."""
    try:
        n = int(os.environ.get("H618_THREADS", ""))
        if n > 0:
            return n
    except ValueError:
        pass
    try:
        return len(os.sched_getaffinity(0)) or 1
    except AttributeError:                          # not Linux
        return os.cpu_count() or 1


def default_cache_mb():
    """H618_WCACHE_MB, else a quarter of RAM kept between 128 MB and 2 GB. It bounds the
    total of all packed weights."""
    try:
        return max(0, int(os.environ.get("H618_WCACHE_MB", "")))
    except ValueError:
        pass
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return 512
    return int(min(max(ram // 4 >> 20, 128), 2048))


class H618Stats(ctypes.Structure):
    _fields_ = [
        ("pack_us", ctypes.c_double),
        ("compute_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("mask_us", ctypes.c_double),
        ("calls", ctypes.c_int64),
        ("macs", ctypes.c_int64),
        ("threads", ctypes.c_int),
        ("cache_bytes", ctypes.c_int64),
        ("cache_entries", ctypes.c_int64),
        ("cache_hits", ctypes.c_int64),
    ]

    def as_dict(self):
        return {f: getattr(self, f) for f, _ in self._fields_}


def library_path():
    """Absolute path of the kernel library, or None when it has not been built."""
    for path in _CANDIDATES:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    return None


def _lib_filename():
    if os.name == "nt":
        return "h618_neon.dll"
    if sys.platform == "darwin":
        return "libh618_neon.dylib"
    return "libh618_neon.so"


def _try_build():
    """In a source checkout, build the library on first use (any CPU architecture)."""
    csrc = os.path.join(_HERE, "..", "csrc")
    src = os.path.join(csrc, "h618_neon.c")
    if not os.path.exists(src):
        return
    try:
        cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if cc:
            cmd = [cc, "-O3", "-shared", "-fPIC", "-pthread", "-fno-math-errno"]
            tune = (["-mcpu=cortex-a53"]
                    if platform.machine().lower() in ("aarch64", "arm64") else [])
            tail = ["-o", os.path.join(csrc, _lib_filename()), src, "-lm"]
            try:
                subprocess.run(cmd + tune + tail, check=True, capture_output=True, timeout=600)
            except subprocess.CalledProcessError:
                subprocess.run(cmd + tail, check=True, capture_output=True, timeout=600)
    except Exception:  # noqa: BLE001 - a missing compiler must not break the import
        pass


def _load():
    path = library_path()
    if path is None:
        _try_build()
        path = library_path()
    if path is None:
        raise OSError("libh618_neon not found (build it with `pip install .` or `sh csrc/build.sh`); "
                      "searched: %s" % [p for p in _CANDIDATES if p])
    lib = ctypes.CDLL(path)
    vp, i, i64, u64, fp, cp = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,
                               ctypes.c_uint64, ctypes.c_void_p, ctypes.c_char_p)
    lib.h618_open.argtypes = [cp]
    lib.h618_open.restype = vp
    lib.h618_close.argtypes = [vp]
    lib.h618_set_threads.argtypes = [vp, i]
    lib.h618_set_threads.restype = i
    lib.h618_set_tiles.argtypes = [vp, i, i, i]
    lib.h618_set_tiles.restype = i
    lib.h618_last_error.argtypes = [vp]
    lib.h618_last_error.restype = cp
    lib.h618_build_info.argtypes = []
    lib.h618_build_info.restype = cp
    lib.h618_get_stats.argtypes = [vp, ctypes.POINTER(H618Stats)]
    lib.h618_reset_stats.argtypes = [vp]

    lib.h618_gemm.argtypes = [vp, i, i, i, fp, i, i, fp, i, i, i, fp, i, i, i, fp, i]
    lib.h618_gemm.restype = i
    lib.h618_wcache_pack.argtypes = [vp, u64, i, i, fp, i, i, i]
    lib.h618_wcache_pack.restype = i
    lib.h618_wcache_gemm.argtypes = [vp, u64, i, i, i, fp, i, i, fp, i, i, i, fp, i]
    lib.h618_wcache_gemm.restype = i
    lib.h618_wcache_drop.argtypes = [vp, u64]
    lib.h618_wcache_drop.restype = i
    lib.h618_wcache_clear.argtypes = [vp]
    lib.h618_wcache_clear.restype = i
    lib.h618_set_wcache_mb.argtypes = [vp, i]
    lib.h618_set_wcache_mb.restype = i
    lib.h618_wcache_size.argtypes = [vp, i, i]
    lib.h618_wcache_size.restype = i64
    lib.h618_wcache_size_prec.argtypes = [vp, i, i, i]
    lib.h618_wcache_size_prec.restype = i64
    lib.h618_panel_prec.argtypes = [i]
    lib.h618_panel_prec.restype = i
    lib.h618_ctx_panel_prec.argtypes = [vp, i]
    lib.h618_ctx_panel_prec.restype = i
    lib.h618_wcache_layout.argtypes = [vp, ctypes.POINTER(i), ctypes.POINTER(i)]
    lib.h618_wcache_layout.restype = i
    lib.h618_wcache_export.argtypes = [vp, u64, fp, i64]
    lib.h618_wcache_export.restype = i64
    lib.h618_wcache_import.argtypes = [vp, u64, i, i, i, i, fp, i64]
    lib.h618_wcache_import.restype = i
    lib.h618_wcache_adopt.argtypes = [vp, u64, i, i, i, i, fp, i64, u64]
    lib.h618_wcache_adopt.restype = i
    lib.h618_wcache_owner.argtypes = [vp, u64]
    lib.h618_wcache_owner.restype = i64

    lib.h618_i8_size.argtypes = [i, i]
    lib.h618_i8_size.restype = i64
    lib.h618_i8_pack.argtypes = [vp, i, i, fp, i, i, fp, fp]
    lib.h618_i8_pack.restype = i
    lib.h618_i8_gemm.argtypes = [vp, i, i, i, fp, i, fp, fp, fp, i, fp, i]
    lib.h618_i8_gemm.restype = i

    lib.h618_silu.argtypes = [vp, fp, i64]
    lib.h618_gelu.argtypes = [vp, fp, i64, i]
    lib.h618_relu.argtypes = [vp, fp, i64]
    lib.h618_axpy.argtypes = [vp, fp, fp, ctypes.c_float, i64]
    lib.h618_scale.argtypes = [vp, fp, ctypes.c_float, i64]
    lib.h618_softmax.argtypes = [vp, fp, i, i]
    lib.h618_rmsnorm.argtypes = [vp, fp, fp, fp, i, i, ctypes.c_float]
    lib.h618_layernorm.argtypes = [vp, fp, fp, fp, fp, i, i, ctypes.c_float]
    lib.h618_bias_add.argtypes = [vp, fp, fp, i, i]
    for name in ("h618_silu", "h618_gelu", "h618_relu", "h618_axpy", "h618_scale",
                 "h618_softmax", "h618_rmsnorm", "h618_layernorm", "h618_bias_add"):
        getattr(lib, name).restype = i
    return lib


class H618:
    """A handle on the kernel library. Calls are serialized: one context owns one thread pool
    and one packing buffer, so it is not meant to be entered from two threads at once."""

    def __init__(self, threads=None, opts=None):
        self.lib = _load()
        spec = opts or (f"threads={int(threads)}" if threads else None)
        extra = os.environ.get("H618_OPTS")        # tuning / A-B runs: "no12=1 kc=384 nc=512"
        if extra:
            spec = f"{spec} {extra}" if spec else extra
        self.ctx = self.lib.h618_open(spec.encode() if spec else None)
        if not self.ctx:
            raise OSError("h618_open() failed: " + self.lib.h618_last_error(None).decode())
        self.lock = threading.RLock()
        self.lib.h618_set_wcache_mb(self.ctx, default_cache_mb())

    def close(self):
        if self.ctx:
            self.lib.h618_close(self.ctx)
            self.ctx = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    def _check(self, rc, what):
        if rc != OK:
            err = self.lib.h618_last_error(self.ctx)
            kind = H618NoMemory if rc == ERR_NOMEM else RuntimeError
            raise kind(f"h618_{what} failed ({rc}): " + (err.decode() if err else ""))

    # -- GEMM ------------------------------------------------------------------------------
    def gemm(self, M, N, K, a, lda, a_prec, b, ldb, b_prec, transpose_b, c, ldc, c_prec,
             accumulate=False, bias=0, relu=False):
        with self.lock:
            self._check(self.lib.h618_gemm(self.ctx, M, N, K, a, lda, a_prec, b, ldb, b_prec,
                                           1 if transpose_b else 0, c, ldc, c_prec,
                                           1 if accumulate else 0, bias or None,
                                           1 if relu else 0), "gemm")

    def wcache_pack(self, key, N, K, b, ldb, b_prec, transpose_b):
        with self.lock:
            self._check(self.lib.h618_wcache_pack(self.ctx, key, N, K, b, ldb, b_prec,
                                                  1 if transpose_b else 0), "wcache_pack")

    def wcache_gemm(self, key, M, N, K, a, lda, a_prec, c, ldc, c_prec,
                    accumulate=False, bias=0, relu=False):
        with self.lock:
            self._check(self.lib.h618_wcache_gemm(self.ctx, key, M, N, K, a, lda, a_prec, c,
                                                  ldc, c_prec, 1 if accumulate else 0,
                                                  bias or None, 1 if relu else 0), "wcache_gemm")

    def wcache_drop(self, key):
        with self.lock:
            return self.lib.h618_wcache_drop(self.ctx, key)

    def wcache_clear(self):
        with self.lock:
            return self.lib.h618_wcache_clear(self.ctx)

    def set_wcache_mb(self, mb):
        with self.lock:
            return self.lib.h618_set_wcache_mb(self.ctx, int(mb))

    def wcache_size(self, N, K, b_prec=None):
        """Float32 slots a packed [N, K] weight takes with this context's tile configuration.

        Without `b_prec` this is the float32-panel size, which is also the buffer size to
        allocate for any precision. With `b_prec` it is exact: a build with FP16 FML packs an
        f16 weight into fp16 panels, so that blob is half as long.
        """
        if b_prec is None:
            return self.lib.h618_wcache_size(self.ctx, int(N), int(K))
        return self.lib.h618_wcache_size_prec(self.ctx, int(N), int(K), int(b_prec))

    def panel_prec(self, b_prec):
        """H618_F32 or H618_F16: the element type a packed weight of `b_prec` is stored in."""
        return int(self.lib.h618_ctx_panel_prec(self.ctx, int(b_prec)))

    def i8_size(self, N, K):
        """Bytes of the int8 form of an [N, K] weight; 0 if the shape is not supported."""
        return int(self.lib.h618_i8_size(int(N), int(K)))

    def i8_pack(self, N, K, w, ldw, transpose_w, packed, scales):
        with self.lock:
            self._check(self.lib.h618_i8_pack(self.ctx, int(N), int(K), w, int(ldw),
                                              1 if transpose_w else 0, packed, scales),
                        "i8_pack")

    def i8_gemm(self, M, N, K, a, lda, packed, scales, c, ldc, bias=0, relu=False):
        with self.lock:
            self._check(self.lib.h618_i8_gemm(self.ctx, int(M), int(N), int(K), a, int(lda),
                                              packed, scales, c, int(ldc), bias,
                                              1 if relu else 0),
                        "i8_gemm")

    def wcache_layout(self):
        """(kc, nr) - the tile configuration a packed blob is only valid under."""
        kc, nr = ctypes.c_int(0), ctypes.c_int(0)
        with self.lock:
            self._check(self.lib.h618_wcache_layout(self.ctx, ctypes.byref(kc),
                                                    ctypes.byref(nr)), "wcache_layout")
        return int(kc.value), int(nr.value)

    def wcache_export(self, key, N, K):
        """The packed panels for `key` as a fresh float32 tensor, or None if not packed.

        The tensor holds bytes/4 float32 slots, so an f16 weight on a build with FP16 FML
        comes back half as long as `wcache_size(N, K)`. The bytes are opaque either way.
        """
        import torch
        size = self.wcache_size(N, K)          # float32-panel bound: enough for any precision
        if size <= 0:
            return None
        buf = torch.empty(int(size), dtype=torch.float32)
        with self.lock:
            got = self.lib.h618_wcache_export(self.ctx, key, buf.data_ptr(), int(size))
        if got <= 0:
            return None
        return buf[:int(got)] if got != size else buf

    def wcache_import(self, key, N, K, b_prec, transpose_b, blob):
        with self.lock:
            self._check(self.lib.h618_wcache_import(self.ctx, key, int(N), int(K), int(b_prec),
                                                    1 if transpose_b else 0,
                                                    blob.data_ptr(), int(blob.numel())),
                        "wcache_import")

    def wcache_adopt(self, key, N, K, b_prec, transpose_b, blob, owner):
        """Use `blob`'s panels in place (no copy); `owner` identifies the mapping."""
        with self.lock:
            self._check(self.lib.h618_wcache_adopt(self.ctx, key, int(N), int(K), int(b_prec),
                                                   1 if transpose_b else 0, blob.data_ptr(),
                                                   int(blob.numel()), int(owner)),
                        "wcache_adopt")

    def wcache_owner(self, key):
        """-1 if `key` is not packed, else the owner of its panels (0: the library's own)."""
        with self.lock:
            return int(self.lib.h618_wcache_owner(self.ctx, key))

    # -- element-wise ----------------------------------------------------------------------
    def silu(self, x, n):
        with self.lock:
            self._check(self.lib.h618_silu(self.ctx, x, n), "silu")

    def gelu(self, x, n, approximate=False):
        with self.lock:
            self._check(self.lib.h618_gelu(self.ctx, x, n, 1 if approximate else 0), "gelu")

    def relu(self, x, n):
        with self.lock:
            self._check(self.lib.h618_relu(self.ctx, x, n), "relu")

    def axpy(self, y, x, alpha, n):
        with self.lock:
            self._check(self.lib.h618_axpy(self.ctx, y, x, float(alpha), n), "axpy")

    def scale(self, x, alpha, n):
        with self.lock:
            self._check(self.lib.h618_scale(self.ctx, x, float(alpha), n), "scale")

    def softmax(self, x, rows, D):
        with self.lock:
            self._check(self.lib.h618_softmax(self.ctx, x, rows, D), "softmax")

    def rmsnorm(self, out, x, w, rows, D, eps):
        with self.lock:
            self._check(self.lib.h618_rmsnorm(self.ctx, out, x, w or None, rows, D, float(eps)),
                        "rmsnorm")

    def layernorm(self, out, x, w, b, rows, D, eps):
        with self.lock:
            self._check(self.lib.h618_layernorm(self.ctx, out, x, w or None, b or None,
                                                rows, D, float(eps)), "layernorm")

    def bias_add(self, y, bias, rows, D):
        with self.lock:
            self._check(self.lib.h618_bias_add(self.ctx, y, bias, rows, D), "bias_add")

    # -- configuration / introspection -----------------------------------------------------
    def set_threads(self, n):
        with self.lock:
            return self.lib.h618_set_threads(self.ctx, int(n))

    def set_tiles(self, mc, nc, kc):
        with self.lock:
            return self.lib.h618_set_tiles(self.ctx, int(mc), int(nc), int(kc))

    def stats(self):
        s = H618Stats()
        self.lib.h618_get_stats(self.ctx, ctypes.byref(s))
        return s.as_dict()

    def reset_stats(self):
        self.lib.h618_reset_stats(self.ctx)

    def info(self):
        st = self.stats()
        return {"library": library_path(), "build": build_info(), "threads": st["threads"],
                "cpu": platform.processor() or platform.machine(),
                "wcache_mb": st["cache_bytes"] >> 20, "wcache_entries": st["cache_entries"],}


def build_info():
    """Compiler, architecture and feature flags the library was built with."""
    try:
        return _load().h618_build_info().decode()
    except (OSError, AttributeError):
        return "unavailable"


_default = None
_default_error = None
_default_lock = threading.Lock()


def default_ctx():
    """The shared kernel-library handle (raises OSError if the library cannot be loaded)."""
    global _default, _default_error
    with _default_lock:
        if _default is None:
            if _default_error is not None:
                raise _default_error
            try:
                _default = H618(threads=default_threads())
            except OSError as e:
                _default_error = e
                raise
        return _default


def available():
    """True if the kernel library loads (never raises)."""
    try:
        default_ctx()
        return True
    except OSError:
        return False


def error():
    """Why the kernel library is unavailable, or None."""
    available()
    return _default_error
