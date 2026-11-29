"""GEMM and fused element-wise ops, dispatched to the H618 kernel library.

Everything here takes and returns CPU tensors and falls back to plain PyTorch whenever the
kernel library cannot be used (unsupported dtype, CUDA tensor, shape it does not handle, or
`H618_MIN_MACS` saying the problem is too small to be worth the packing). The library is
addressed through ctypes, so a call costs one FFI round trip - roughly a microsecond - which
is why very small matrices stay on the CPU.

Precision: "f32" (exact), "f16" and "bf16" store A and B rounding to half/bfloat16 and
accumulate in float32. The output of mm_raw()/gemm() is float32 in that
case: the rounding error shows up where it really happens instead of being hidden by a
second rounding of the result.
"""
import os
import threading
import time

import torch
import torch.nn.functional as F

from . import _lib, wcache

MIN_MACS = int(os.environ["H618_MIN_MACS"]) if os.environ.get("H618_MIN_MACS") else None
# Linear layers in inference keep their packed weight, and compare with torch very differently
# from a general matmul, so they have their own threshold. None: same as MIN_MACS.
LINEAR_MIN_MACS = MIN_MACS
_NEVER = 1 << 62

ENABLED = os.environ.get("H618_DISABLE", "0") not in ("1", "true", "yes")
_precision = os.environ.get("H618_PRECISION", "f32")
if _precision not in _lib.PRECISIONS:
    _precision = "f32"

# Cached inference Linear calls take a short path through Python (see _linear_hit).
# H618_FASTPATH=0 sends them through the general one, for A/B measurements.
FASTPATH = os.environ.get("H618_FASTPATH", "1") not in ("0", "false", "no")
# Who runs the two matmuls of a Linear layer's backward pass: "torch" or "kernels". torch was
# faster on every shape measured on the H618 (the kernels reached 0.25x to 0.76x of it).
BACKWARD = os.environ.get("H618_BACKWARD", "torch")

PRECISIONS = tuple(_lib.PRECISIONS)                       # ("f32", "f16", "bf16")
_TORCH_DT = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
_DT_PREC = {v: k for k, v in _TORCH_DT.items()}
_SUPPORTED = tuple(_TORCH_DT.values())

_lock = threading.Lock()
_stats = {"gemm_calls": 0, "gemm_macs": 0, "gemm_time": 0.0, "cpu_calls": 0, "cpu_macs": 0,
          "cpu_time": 0.0, "eltwise_calls": 0, "eltwise_elems": 0, "linear_hits": 0}


def set_precision(name):
    """Store A and B as `name` ("f32", "f16", "bf16"); accumulate in float32. Returns the old value."""
    global _precision
    if name not in _lib.PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, not {name!r}")
    with _lock:
        prev, _precision = _precision, name
    return prev


def get_precision():
    return _precision


def set_enabled(flag):
    """Turn dispatch to the kernel library on or off; returns the previous state."""
    global ENABLED
    prev, ENABLED = ENABLED, bool(flag)
    return prev


def is_enabled():
    return ENABLED and _lib.available()


def set_threads(n):
    """Number of worker threads the kernel library uses."""
    return _lib.default_ctx().set_threads(n)


def stats(reset=False):
    """Counters from the C library merged with the Python-side dispatch counters."""
    out = dict(_stats)
    try:
        c = _lib.default_ctx().stats()
    except OSError:
        c = {}
    out.update({"lib_" + k: v for k, v in c.items()})
    out["precision"] = _precision
    out["min_macs"] = MIN_MACS
    out["linear_min_macs"] = LINEAR_MIN_MACS
    if reset:
        with _lock:
            for k in _stats:
                _stats[k] = 0
        try:
            _lib.default_ctx().reset_stats()
        except OSError:
            pass
    return out


def release():
    """Drop the packed-weight cache and the library's buffers."""
    from . import wcache
    wcache.clear()


def _warn_once(store, key, msg):
    if key not in store:
        store.add(key)
        print(f"h618_torch: {msg}")


_WARNED = set()


def _usable(*ts):
    """Can these tensors go to the kernel library (ignoring size)?"""
    if not ENABLED or not _lib.available():
        return False
    for t in ts:
        if not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dtype not in _SUPPORTED:
            return False
    return True


def _contig(t):
    return t if t.is_contiguous() else t.contiguous()


def _store(t, precision=None):
    """(contiguous tensor, prec code): A/B rounded to the requested storage precision."""
    want = _TORCH_DT.get(precision or _precision, torch.float32)
    t = _contig(t)
    if want != torch.float32 and t.dtype == torch.float32:
        t = t.to(want)
    return t, _lib.PRECISIONS[_DT_PREC.get(t.dtype, "f32")]


def _out_dtype(*ts):
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        if any(t.dtype == dt for t in ts):
            return dt
    return torch.float32


def _cpu_gemm(a, b, bias=None, relu=False, out=None, accumulate=False, transpose_b=False):
    """torch's own matmul - the reference, and the fallback whenever the kernels cannot run."""
    t0 = time.perf_counter()
    r = a @ (b.transpose(0, 1) if transpose_b else b)
    if bias is not None:
        r = r + bias
    if relu:
        r = torch.relu_(r)
    if out is not None:
        out.copy_(out + r if accumulate else r)
        r = out
    if a.dim() == 2 and b.dim() == 2:
        n = b.shape[0] if transpose_b else b.shape[1]
        with _lock:
            _stats["cpu_calls"] += 1
            _stats["cpu_macs"] += int(a.shape[0]) * int(a.shape[1]) * int(n)
            _stats["cpu_time"] += time.perf_counter() - t0
    return r


def _best(fn, reps=3):
    fn()
    t = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t = min(t, time.perf_counter() - t0)
    return t


_calibrating = False


def _calibrate_matmul(verbose):
    """Threshold for a general matmul: two fresh operands, nothing cached."""
    wins = {}
    for n in (256, 512):
        a, b = torch.randn(n, n), torch.randn(n, n)
        tl = _best(lambda: _gemm2d(a, b, None, False, None, False, False, "f32", None))
        tc = _best(lambda: a @ b)
        wins[n] = tc / tl                       # >1: the library is faster
        if verbose:
            print(f"  calibrate matmul {n}^3: lib {tl * 1e6:8.1f} us  torch {tc * 1e6:8.1f} us  "
                  f"ratio {wins[n]:.2f}x")
    if wins[512] > 1.05:
        return 0 if wins[256] > 1.05 else 256 ** 3
    return _NEVER


def _calibrate_linear(verbose):
    """Threshold for an inference nn.Linear: the weight is packed once and reused.

    Returns the size of the smallest probe from which the library wins every larger one.
    """
    from . import wcache
    saved_dir, wcache._dir = wcache._dir, None  # random probe weights stay off the disk
    name, limit = ("calibrate", "linear"), _NEVER
    try:
        for M, n in reversed(((1, 256), (1, 512), (8, 512), (64, 512))):
            x, w, bias = torch.randn(M, n), torch.randn(n, n), torch.randn(n)
            wcache.drop(name)
            tl = _best(lambda: _gemm2d(x, w, bias, False, None, False, True, "f32", name), 7)
            tc = _best(lambda: F.linear(x, w, bias), 7)
            if verbose:
                print(f"  calibrate linear M={M:<3d} {n}x{n}: lib {tl * 1e6:8.1f} us  "
                      f"torch {tc * 1e6:8.1f} us  ratio {tc / tl:.2f}x")
            if tc / tl <= 1.05:
                break
            limit = M * n * n
    finally:
        wcache.drop(name)
        wcache._dir = saved_dir
    return limit


def describe_threshold(macs):
    return f"from {macs:,} MACs" if macs < _NEVER else "never (torch is faster here)"


def calibrate(verbose=False):
    """Measure the sizes from which the kernel library beats torch on this machine.

    Two workloads are timed, because one can win while the other loses: a general matmul
    (sets MIN_MACS, also used for training) and a Linear layer with a cached weight (sets
    LINEAR_MIN_MACS, used in inference). Returns MIN_MACS.
    """
    global MIN_MACS, LINEAR_MIN_MACS, _calibrating
    if _calibrating or not ENABLED or not _lib.available():
        return MIN_MACS if MIN_MACS is not None else 0
    _calibrating = True
    try:
        # the probes' torch side must be stock torch even inside fast_mode(); calibration runs
        # on first use, which may be inside the caller's inference_mode(), and the probe
        # weights must be ordinary tensors to be cached like a model's
        with torch._C.DisableTorchFunction(), torch.inference_mode(False), torch.no_grad():
            matmul_macs = _calibrate_matmul(verbose)
            linear_macs = _calibrate_linear(verbose)
        MIN_MACS, LINEAR_MIN_MACS = matmul_macs, linear_macs
    finally:
        _calibrating = False
    if verbose:
        print(f"  -> kernels for matmul: {describe_threshold(MIN_MACS)}")
        print(f"  -> kernels for inference Linear: {describe_threshold(LINEAR_MIN_MACS)}")
    return MIN_MACS


def threshold(precision=None, linear=False):
    """MAC count from which ops dispatch to the kernel library (calibrating on first use).

    linear=True: the threshold for an inference Linear layer (cached weight)."""
    if MIN_MACS is None:
        calibrate()
    if linear and LINEAR_MIN_MACS is not None:
        return LINEAR_MIN_MACS
    return MIN_MACS


def _gemm_core(a, b, bias, relu, out, accumulate, transpose_b, precision, cache_b):
    """One library call: `out` is a contiguous float32/float16 [M, N] tensor."""
    M, K = a.shape
    N = out.shape[1]
    a_use, ap = _store(a, precision)
    bptr = bias.data_ptr() if bias is not None else 0
    cprec = _lib.PRECISIONS[_DT_PREC[out.dtype]]
    ctx = _lib.default_ctx()
    key = None
    if cache_b:
        from . import wcache
        key = wcache.ensure(cache_b, b, precision, transpose_b)    # None: over the budget
    if key is not None:
        ctx.wcache_gemm(key, M, N, K, a_use.data_ptr(), a_use.stride(0), ap,
                        out.data_ptr(), out.stride(0), cprec, accumulate, bptr, relu)
    else:
        b_use, bp = _store(b, precision)
        ctx.gemm(M, N, K, a_use.data_ptr(), a_use.stride(0), ap,
                 b_use.data_ptr(), b_use.stride(0), bp, transpose_b,
                 out.data_ptr(), out.stride(0), cprec, accumulate, bptr, relu)


def _gemm2d(a, b, bias, relu, out, accumulate, transpose_b, precision, cache_b):
    """Dispatch to the library, using a float32 scratch buffer when `out` is bf16 or strided."""
    M = a.shape[0]
    N = b.shape[0] if transpose_b else b.shape[1]
    if out is not None and out.shape != (M, N):
        raise RuntimeError(f"out has shape {tuple(out.shape)}, expected {(M, N)}")
    if out is not None and out.dtype == torch.float32 and out.is_contiguous():
        _gemm_core(a, b, bias, relu, out, accumulate, transpose_b, precision, cache_b)
        return out
    if out is not None and out.dtype == torch.float16 and out.is_contiguous() and not accumulate:
        _gemm_core(a, b, bias, relu, out, False, transpose_b, precision, cache_b)
        return out
    work = (out.to(torch.float32).contiguous() if (out is not None and accumulate)
            else torch.empty(M, N, dtype=torch.float32))
    _gemm_core(a, b, bias, relu, work, bool(out is not None and accumulate),
               transpose_b, precision, cache_b)
    if out is None:
        return work
    out.copy_(work)
    return out



def gemm(a, b, bias=None, relu=False, out=None, accumulate=False, transpose_b=False,
         precision=None, cache_b=None, force=False):
    """C = A @ B (+ bias) (ReLU) on the H618 cores; falls back to torch when that is faster.

    a: [M, K]; b: [K, N], or [N, K] with transpose_b=True (torch's Linear layout).
    bias: optional [N]; relu: apply ReLU while the tiles are written back.
    out: optional [M, N] float32/float16 tensor to write into (accumulate: out += C).
    cache_b: name under which B's packed form is cached (see h618_torch.wcache), for
    inference loops that reuse the same weight matrix.
    """
    # The kernels write through a raw pointer, which autograd cannot see: a result from them
    # would silently carry no gradient. torch handles every call that needs one.
    if _needs_grad(a, b, bias, out):
        return _cpu_gemm(a, b, bias, relu, out, accumulate, transpose_b)
    if not (_usable(a, b) and a.dim() == 2 and b.dim() == 2 and a.numel() and b.numel()):
        return _cpu_gemm(a, b, bias, relu, out, accumulate, transpose_b)
    M, K = a.shape
    K2, N = b.shape if not transpose_b else (b.shape[1], b.shape[0])
    if K != K2:
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({M}x{K} and "
                           f"{b.shape[1]}x{b.shape[0] if transpose_b else K2}x{N})")
    if not force and M * N * K < threshold(precision, linear=cache_b is not None and transpose_b):
        return _cpu_gemm(a, b, bias, relu, out, accumulate, transpose_b)
    if bias is not None:
        bias = bias.reshape(-1)
        if bias.numel() != N or not _usable(bias):
            return _cpu_gemm(a, b, bias, relu, out, accumulate, transpose_b)
        bias = _contig(bias).to(torch.float32)
    t0 = time.perf_counter()
    y = _gemm2d(a, b, bias, relu, out, accumulate, transpose_b, precision or _precision, cache_b)
    with _lock:
        _stats["gemm_calls"] += 1
        _stats["gemm_macs"] += M * N * K
        _stats["gemm_time"] += time.perf_counter() - t0
    return y


def mm_raw(a, b, out=None, accumulate=False, precision=None):
    """C = A @ B straight on the kernel library: no size threshold, no fallback.

    For 2-D CPU tensors of a supported dtype this always runs the C kernels; anything else
    (CUDA, odd dtypes) goes through torch. Benchmarks and tests use this to measure the
    kernels themselves rather than the dispatcher.
    """
    if not (_usable(a, b) and a.dim() == 2 and b.dim() == 2 and a.numel() and b.numel()):
        return _cpu_gemm(a, b, None, False, out, accumulate)
    return gemm(a, b, out=out, accumulate=accumulate, precision=precision, force=True)


def matmul2d(a, b):
    """torch-compatible matmul for 2-D operands, with torch's dtype promotion."""
    return gemm(a, b).to(_out_dtype(a, b))


def _linear_hit(x, weight, bias, relu, name):
    """A float32 Linear call whose weight is already packed, with only the checks needed to
    be safe. Returns None for anything else, and the general path then handles it (including
    packing). On the H618 the general path's bookkeeping costs several hundred microseconds
    per call, which is most of a small layer.
    """
    ent = wcache._entries.get(name)
    if ent is None or ent["ref"]() is not weight or ent["ver"] != weight._version:
        return None
    meta, shape_w = ent["meta"], ent["sig"][0]
    if (meta["prec"] != _precision or not meta["tb"] or weight.shape != shape_w
            or weight.dtype is not ent["sig"][1]):
        return None
    if (not isinstance(x, torch.Tensor) or x.dtype is not torch.float32 or not x.is_cpu
            or not x.is_contiguous()):
        return None
    shape = x.shape
    N, K = shape_w
    if not shape or shape[-1] != K:
        return None
    M = x.numel() // K
    if not M or M * N * K < threshold(linear=True):
        return None
    bptr = None
    if bias is not None:
        if (bias.dtype is not torch.float32 or not bias.is_cpu or bias.shape != (N,)
                or not bias.is_contiguous()):
            return None
        bptr = bias.data_ptr()
    t0 = time.perf_counter()
    y = torch.empty(*shape[:-1], N, dtype=torch.float32)
    ctx = _lib.default_ctx()
    with ctx.lock:
        rc = ctx.lib.h618_wcache_gemm(ctx.ctx, ent["key"], M, N, K, x.data_ptr(), K, 0,
                                      y.data_ptr(), N, 0, 0, bptr, 1 if relu else 0)
    if rc != 0:                      # e.g. the library dropped the entry: ensure() repacks it
        return None
    with _lock:
        _stats["gemm_calls"] += 1
        _stats["linear_hits"] += 1
        _stats["gemm_macs"] += M * N * K
        _stats["gemm_time"] += time.perf_counter() - t0
    return y


def _linear_impl(x, weight, bias, act, cache_w=None):
    """(y, pre): the activation runs on the kernel; `pre` is the pre-activation for
    silu/gelu (needed by backward) and empty when it is not (relu is fused into the GEMM)."""
    act = act or ""
    shape = x.shape
    z = gemm(_contig(x).reshape(-1, shape[-1]), weight, bias, relu=(act == "relu"),
             transpose_b=True, cache_b=cache_w)
    N = weight.shape[0]
    if act in ("", "relu"):
        return z.reshape(*shape[:-1], N), _empty()
    return _act_impl(z, act).reshape(*shape[:-1], N), z.reshape(*shape[:-1], N)


def linear(x, weight, bias=None, act=None, cache_w=None):
    """y = x @ weight.T + bias, optionally with a fused activation ("relu", "silu", "gelu").

    cache_w: name under which weight's packed form is kept (inference loops; see
    h618_torch.wcache). Ignored when the call needs gradients.
    """
    if cache_w is not None and isinstance(weight, torch.Tensor) and weight.is_inference():
        cache_w = None                  # no version counter: changes could not be noticed
    if (cache_w is not None and FASTPATH and ENABLED and act in (None, "", "relu")
            and not _needs_grad(x, weight, bias)):
        y = _linear_hit(x, weight, bias, act == "relu", cache_w)
        if y is not None:
            return y
    ok = (_usable(x, weight) and x.numel() and x.shape[-1] == weight.shape[1]
          and (bias is None or (_usable(bias) and bias.numel() == weight.shape[0])))
    if not ok:
        return _act_apply(F.linear(x, weight, bias), act)
    if _needs_grad(x, weight, bias):
        if not _HAS_CUSTOM_OP:
            return _act_apply(F.linear(x, weight, bias), act)
        y, _pre = _op_linear(x, weight, bias if bias is not None else _empty(), act or "", "")
        return y
    return _linear_impl(x, weight, bias, act, cache_w)[0]


def _empty():
    return torch.empty(0, dtype=torch.float32)


def bmm(a, b):
    """Batched matmul for 3-D operands; loops over the batch on the kernel library."""
    if _needs_grad(a, b) or not (_usable(a, b) and a.dim() == 3 and b.dim() == 3 and a.shape[0] == b.shape[0]):
        return torch.bmm(a, b)
    B, M, K = a.shape
    if b.shape[1] != K:
        raise RuntimeError(f"bmm: {tuple(a.shape)} and {tuple(b.shape)} cannot be multiplied")
    N = b.shape[2]
    out = torch.empty(B, M, N, dtype=_out_dtype(a, b))
    for i in range(B):
        gemm(a[i], b[i], out=out[i])
    return out


def matmul(a, b):
    """torch.matmul with the matmul-shaped work on the kernel library (torch under autograd)."""
    if _needs_grad(a, b):
        return torch.matmul(a, b)
    if not _usable(a, b):
        return a @ b
    if a.dim() == 2 and b.dim() == 2:
        return matmul2d(a, b)
    if a.dim() == 0 or b.dim() == 0:
        return a * b
    if a.dim() == 1 and b.dim() == 1:
        return (a * b).sum()
    if a.dim() == 1:
        return matmul(a.unsqueeze(0), b).squeeze(-2)
    if b.dim() == 1:
        return matmul(a, b.unsqueeze(-1)).squeeze(-1)
    if b.dim() == 2:                      # x @ weight.T-like: flatten the leading dims
        M, K = a.shape[-2:]
        out = gemm(a.reshape(-1, K), b)
        return out.reshape(*a.shape[:-1], b.shape[1]).to(_out_dtype(a, b))
    bb = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = a.expand(*bb, *a.shape[-2:])
    b = b.expand(*bb, *b.shape[-2:])
    M, K = a.shape[-2:]
    N = b.shape[-1]
    out = torch.empty(*bb, M, N, dtype=_out_dtype(a, b))
    a2, b2, o2 = a.reshape(-1, M, K), b.reshape(-1, K, N), out.reshape(-1, M, N)
    for i in range(a2.shape[0]):
        gemm(a2[i], b2[i], out=o2[i])
    return out


def addmm(inp, m1, m2, beta=1, alpha=1):
    """torch.addmm: beta*inp + alpha*(m1 @ m2), matmul on the kernel library."""
    y = matmul(m1, m2)
    if alpha != 1:
        y = y * alpha
    if beta == 0:
        return y
    return y + (inp if beta == 1 else inp * beta)


def baddbmm(inp, b1, b2, beta=1, alpha=1):
    """torch.baddbmm: beta*inp + alpha*(b1 @ b2)."""
    y = bmm(b1, b2)
    if alpha != 1:
        y = y * alpha
    if beta == 0:
        return y
    return y + (inp if beta == 1 else inp * beta)


def _needs_grad(*ts):
    return torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad
                                           for t in ts)


def _act_apply(y, act):
    """Reference activations, used whenever the library cannot run."""
    if not act:
        return y
    if act == "relu":
        return F.relu(y)
    if act == "silu":
        return F.silu(y)
    if act in ("gelu", "gelu_erf"):
        return F.gelu(y, approximate="none")
    if act == "gelu_tanh":
        return F.gelu(y, approximate="tanh")
    raise ValueError(f"unknown activation {act!r}")


def _act_grad(z, act):
    """d act(z) / dz, element-wise; `z` is the pre-activation."""
    if act == "relu":
        return (z > 0).to(z.dtype)
    if act == "silu":
        s = torch.sigmoid(z)
        return s * (1 + z * (1 - s))
    if act in ("gelu", "gelu_erf"):
        c = 0.7071067811865476                     # 1/sqrt(2)
        phi = torch.exp(-0.5 * z * z) * 0.3989422804014327
        return 0.5 * (1 + torch.erf(z * c)) + z * phi
    if act == "gelu_tanh":
        k = 0.7978845608028654                     # sqrt(2/pi)
        t = torch.tanh(k * (z + 0.044715 * z.pow(3)))
        return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * k * (1 + 3 * 0.044715 * z * z)
    raise ValueError(f"unknown activation {act!r}")


def _act_impl(x, act):
    """Kernel application without autograd: one copy, then the C loop in place.

    The C write goes through data_ptr, so autograd cannot see it: callers must send tensors
    that need gradients down a differentiable path instead (see silu/gelu/relu).
    """
    if act == "relu":
        return relu(x)
    y = _contig(x).to(torch.float32).clone()      # the C kernels are float32 only
    ctx = _lib.default_ctx()
    n = y.numel()
    if act == "silu":
        ctx.silu(y.data_ptr(), n)
    elif act in ("gelu", "gelu_erf", "gelu_tanh"):
        ctx.gelu(y.data_ptr(), n, act == "gelu_tanh")
    else:
        raise ValueError(f"unknown activation {act!r}")
    with _lock:
        _stats["eltwise_calls"] += 1
        _stats["eltwise_elems"] += n
    return y.to(x.dtype)


def relu(x):
    """Out-of-place ReLU on the C kernel (falls back to torch when the library cannot run).

    Forward-only: the kernel writes into a copy through data_ptr, which autograd cannot see,
    so training keeps torch's ReLU (the mask is the whole backward pass and it is free there).
    """
    if _needs_grad(x) or not _usable(x) or not x.numel():
        return torch.relu(x)
    y = _contig(x).to(torch.float32).clone()
    _lib.default_ctx().relu(y.data_ptr(), y.numel())
    return y.to(x.dtype)


def silu(x):
    """SiLU / swish = x*sigmoid(x). Differentiable: one custom op, kernel in the forward."""
    if not _usable(x) or not x.numel():
        return F.silu(x)
    if _needs_grad(x):
        return _op_eltwise(x, "silu") if _HAS_CUSTOM_OP else F.silu(x)
    return _act_impl(x, "silu")


def gelu(x, approximate="none"):
    """GELU (erf by default, "tanh" for the tanh approximation)."""
    act = "gelu_tanh" if approximate == "tanh" else "gelu"
    if not _usable(x) or not x.numel():
        return F.gelu(x, approximate=approximate)
    if _needs_grad(x):
        return _op_eltwise(x, act) if _HAS_CUSTOM_OP else F.gelu(x, approximate=approximate)
    return _act_impl(x, act)


def softmax(x, dim=-1):
    """Row-wise softmax over the last dimension, on the C kernel (forward only)."""
    if (dim not in (-1, x.dim() - 1) or not _usable(x) or x.dim() < 1 or not x.numel()
            or _needs_grad(x)):
        return torch.softmax(x, dim=dim)
    shape = x.shape
    rows = x.numel() // shape[-1]
    y = _contig(x).to(torch.float32).reshape(rows, shape[-1]).clone()
    _lib.default_ctx().softmax(y.data_ptr(), rows, shape[-1])
    with _lock:
        _stats["eltwise_calls"] += 1
        _stats["eltwise_elems"] += y.numel()
    return y.reshape(shape).to(x.dtype)


def rmsnorm(x, weight, eps=1e-6):
    """RMSNorm over the last dimension (forward only; torch equivalent under autograd)."""
    D = x.shape[-1]
    if (not _usable(x) or not _usable(weight) or weight.numel() != D or not x.numel()
            or _needs_grad(x, weight)):
        xf = x.to(torch.float32)
        r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return (xf * r * weight.to(torch.float32)).to(x.dtype)
    rows = x.numel() // D
    xf = _contig(x).to(torch.float32).reshape(rows, D)
    out = torch.empty_like(xf)
    w = _contig(weight).to(torch.float32)
    _lib.default_ctx().rmsnorm(out.data_ptr(), xf.data_ptr(), w.data_ptr(), rows, D, eps)
    return out.reshape(x.shape).to(x.dtype)


def layernorm(x, weight, bias, eps=1e-5):
    """LayerNorm over the last dimension (forward only; torch equivalent under autograd)."""
    D = x.shape[-1]
    if (not _usable(x) or not x.numel() or _needs_grad(x, weight, bias)
            or (weight is not None and (not _usable(weight) or weight.numel() != D))
            or (bias is not None and (not _usable(bias) or bias.numel() != D))):
        return F.layer_norm(x, (D,), weight, bias, eps)
    rows = x.numel() // D
    xf = _contig(x).to(torch.float32).reshape(rows, D)
    out = torch.empty_like(xf)
    w = _contig(weight).to(torch.float32) if weight is not None else None
    b = _contig(bias).to(torch.float32) if bias is not None else None
    _lib.default_ctx().layernorm(out.data_ptr(), xf.data_ptr(),
                                 w.data_ptr() if w is not None else 0,
                                 b.data_ptr() if b is not None else 0, rows, D, eps)
    return out.reshape(x.shape).to(x.dtype)


def bias_add(y, bias):
    """y += bias, in place, on the C kernel (rows x D). Falls back under autograd."""
    D = bias.numel()
    if (not _usable(y, bias) or _needs_grad(y, bias) or y.dtype != torch.float32 or not D
            or y.numel() % D or not y.numel() or not y.is_contiguous()):
        return y.add_(bias)
    rows = y.numel() // D
    b = _contig(bias).to(torch.float32)
    _lib.default_ctx().bias_add(y.reshape(rows, D).data_ptr(), b.data_ptr(), rows, D)
    return y


def scale(x, alpha):
    """x *= alpha, in place, on the C kernel. Falls back under autograd."""
    if (not _usable(x) or _needs_grad(x) or not x.numel() or x.dtype != torch.float32
            or not x.is_contiguous()):
        return x.mul_(alpha)
    _lib.default_ctx().scale(x.data_ptr(), float(alpha), x.numel())
    return x


def axpy(y, x, alpha=1.0):
    """y += alpha*x, in place, on the C kernel. Falls back under autograd."""
    if (not _usable(x, y) or _needs_grad(x, y) or x.numel() != y.numel() or not x.numel()
            or y.dtype != torch.float32 or x.dtype != torch.float32
            or not y.is_contiguous() or not x.is_contiguous()):
        return y.add_(x, alpha=alpha)
    _lib.default_ctx().axpy(y.data_ptr(), x.data_ptr(), float(alpha), y.numel())
    return y


# --------------------------------------------------------------------------------------
# torch custom ops: the same kernels, reachable from autograd (and from torch.compile)
#
# Two ops cover the differentiable surface: h618::linear (GEMM + optional activation) and
# h618::eltwise (activation alone). The backward products are GEMMs too, so the gradient
# work goes through the same kernels as the forward pass. When torch is older than 2.4 and
# has no torch.library.custom_op, _HAS_CUSTOM_OP stays False and the public functions use
# torch's own kernels whenever gradients are involved.
# --------------------------------------------------------------------------------------
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")


def _noop(*_args, **_kw):
    return None


if _HAS_CUSTOM_OP:
    try:
        @torch.library.custom_op("h618::linear", mutates_args=())
        def _op_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                       act: str, cache_w: str) -> tuple[torch.Tensor, torch.Tensor]:
            """y = act(x @ weight.T + bias); returns (y, pre-activation)."""
            return _linear_impl(x, weight, None if bias.numel() == 0 else bias, act,
                                cache_w or None)

        @_op_linear.register_fake
        def _(x, weight, bias, act, cache_w):
            y = x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32)
            return y, y

        def _backward_mm(a, b):
            if BACKWARD == "torch":
                with torch._C.DisableTorchFunction():       # also under fast_mode()
                    return a @ b.to(a.dtype)
            return gemm(_contig(a), b)

        def _lin_setup(ctx, inputs, output):
            x, weight, bias, act, _cache = inputs
            ctx.act = act
            y, pre = output
            ctx.save_for_backward(x, weight, bias, pre if pre.numel() else y)

        def _lin_backward(ctx, gy, _gpre):
            x, weight, bias, saved = ctx.saved_tensors
            act = ctx.act
            if gy is None:
                return None, None, None, None, None
            if act == "relu":
                gz = gy * (saved > 0)
            elif act:
                gz = gy * _act_grad(saved, act)
            else:
                gz = gy
            need = ctx.needs_input_grad
            x2 = _contig(x).reshape(-1, x.shape[-1])
            gz2 = _contig(gz).reshape(-1, gz.shape[-1])
            gx = gw = None
            if need[0]:
                gx = _backward_mm(gz2, weight).reshape(x.shape).to(x.dtype)
            if need[1]:
                gw = _backward_mm(gz2.t(), x2).to(weight.dtype)
            gb = gz2.sum(0).to(bias.dtype) if (need[2] and bias.numel()) else None
            return gx, gw, gb, None, None

        torch.library.register_autograd("h618::linear", _lin_backward,
                                        setup_context=_lin_setup)

        @torch.library.custom_op("h618::eltwise", mutates_args=())
        def _op_eltwise(x: torch.Tensor, act: str) -> torch.Tensor:
            """act(x) for act in {silu, gelu, gelu_tanh, relu}."""
            return _act_impl(x, act)

        @_op_eltwise.register_fake
        def _(x, act):
            return torch.empty_like(x, dtype=torch.float32)

        def _elt_setup(ctx, inputs, output):
            x, act = inputs
            ctx.act = act
            ctx.save_for_backward(x)

        def _elt_backward(ctx, gy):
            (x,) = ctx.saved_tensors
            return gy * _act_grad(x, ctx.act), None

        torch.library.register_autograd("h618::eltwise", _elt_backward,
                                        setup_context=_elt_setup)
    except Exception as _e:  # noqa: BLE001 - an older/incompatible torch must not break import
        _HAS_CUSTOM_OP = False
        _CUSTOM_OP_ERROR = _e



