"""NEON training kernels for the H618: forward AND backward of LayerNorm, GELU, SiLU, global average
pooling and fused softmax cross-entropy (libh618_train.so). Only used while gradients are being taken;
inference and anything unsupported goes to torch (or the library's forward kernels) untouched.

    from h618_torch import trainops
    trainops.patch(model)                 # nn.GELU / nn.SiLU / nn.AdaptiveAvgPool2d(1)
    loss = trainops.cross_entropy(logits, labels)      # drop-in for F.cross_entropy on [B, V] logits
    trainops.unpatch(model)
"""
import ctypes
import types
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _native

def _load():
    return _native.load("h618_train", "H618_TRAIN_LIB") or False
def available(): return bool(_load())

NTHREADS = 4
def _p(t): return ctypes.c_void_p(t.data_ptr()) if t is not None else None
def _grad_wanted(*ts):
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in ts)
def _f32(*ts): return all(t is None or (t.dtype == torch.float32 and t.device.type == "cpu") for t in ts)


class _LN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, eps):
        lib = _load(); x = x.contiguous(); D = x.shape[-1]; R = x.numel() // D
        y = torch.empty_like(x); mean = torch.empty(R); rstd = torch.empty(R)
        wc = w.contiguous() if w is not None else None; bc = b.contiguous() if b is not None else None
        if lib.h618_ln_forward(_p(x), _p(wc), _p(bc), ctypes.c_float(eps), _p(y), _p(mean), _p(rstd), R, D, NTHREADS) != 0:
            raise RuntimeError("h618 layernorm forward failed")
        ctx.save_for_backward(x, wc, mean, rstd); ctx.has = (w is not None, b is not None)
        return y
    @staticmethod
    def backward(ctx, dy):
        lib = _load(); x, w, mean, rstd = ctx.saved_tensors; D = x.shape[-1]; R = x.numel() // D
        dy = dy.contiguous(); dx = torch.empty_like(x)
        dw = torch.empty(D) if ctx.has[0] and ctx.needs_input_grad[1] else None
        db = torch.empty(D) if ctx.has[1] and ctx.needs_input_grad[2] else None
        if lib.h618_ln_backward(_p(dy), _p(x), _p(w), _p(mean), _p(rstd), _p(dx), _p(dw), _p(db), R, D, NTHREADS) != 0:
            raise RuntimeError("h618 layernorm backward failed")
        return dx, dw, db, None

def layer_norm(x, w, b, eps=1e-5):
    """Our kernel (forward+backward). Measured at parity with torch's (0.93-1.04x), so patch() does not use it."""
    if not (available() and _f32(x, w, b) and _grad_wanted(x, w, b) and x.dim() >= 1 and x.shape[-1] >= 1):
        return F.layer_norm(x, (x.shape[-1],), w, b, eps)
    return _LN.apply(x, w, b, eps)


class _Act(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kind):
        lib = _load(); x = x.contiguous(); y = torch.empty_like(x)
        lib.h618_act_forward(_p(x), _p(y), ctypes.c_longlong(x.numel()), kind, NTHREADS)
        ctx.save_for_backward(x); ctx.kind = kind
        return y
    @staticmethod
    def backward(ctx, dy):
        lib = _load(); (x,) = ctx.saved_tensors; dy = dy.contiguous(); dx = torch.empty_like(x)
        lib.h618_act_backward(_p(dy), _p(x), _p(dx), ctypes.c_longlong(x.numel()), ctx.kind, NTHREADS)
        return dx, None

def silu(x):
    return _Act.apply(x, 0) if (available() and _f32(x) and _grad_wanted(x) and x.numel()) else F.silu(x)
def gelu(x, approximate="none"):
    if available() and _f32(x) and _grad_wanted(x) and x.numel():
        return _Act.apply(x, 1 if approximate == "none" else 2)
    return F.gelu(x, approximate=approximate)


class _GAP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        lib = _load(); x = x.contiguous(); N, C, H, W = x.shape; y = torch.empty(N, C, 1, 1)
        lib.h618_gap_forward(_p(x), _p(y), N * C, H * W, NTHREADS); ctx.shape = x.shape
        return y
    @staticmethod
    def backward(ctx, dy):
        lib = _load(); N, C, H, W = ctx.shape; dx = torch.empty(ctx.shape); dy = dy.contiguous()
        lib.h618_gap_backward(_p(dy), _p(dx), N * C, H * W, NTHREADS)
        return dx

def global_avg_pool(x):
    if available() and _f32(x) and x.dim() == 4 and _grad_wanted(x) and x.shape[2] * x.shape[3] > 0:
        return _GAP.apply(x)
    return F.adaptive_avg_pool2d(x, 1)


class _CE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, ignore_index):
        lib = _load(); z = logits.contiguous(); B, V = z.shape
        lab = labels.contiguous(); d = torch.empty_like(z); loss = ctypes.c_double(0.0)
        rc = lib.h618_ce_forward_backward(_p(z), _p(lab), _p(d), ctypes.byref(loss), B, V, ignore_index, NTHREADS)
        if rc != 0: raise RuntimeError("h618 cross-entropy failed (code %d; labels out of range?)" % rc)
        ctx.save_for_backward(d)
        return torch.tensor(loss.value, dtype=torch.float32)
    @staticmethod
    def backward(ctx, g):
        (d,) = ctx.saved_tensors
        return d * g, None, None

def cross_entropy(logits, labels, ignore_index=-100):
    """F.cross_entropy for [B, V] float32 logits and int64 class indices (mean reduction, no smoothing/weights).
    The gradient is produced in the same pass as the loss."""
    if (available() and _f32(logits) and logits.dim() == 2 and labels.dim() == 1 and labels.dtype == torch.int64
            and labels.shape[0] == logits.shape[0] and logits.shape[1] >= 64 and _grad_wanted(logits)):   # V < 64: torch is faster
        return _CE.apply(logits, labels, ignore_index)
    return F.cross_entropy(logits, labels, ignore_index=ignore_index)


def _gelu_forward(self, x): return gelu(x, self.approximate)
def _silu_forward(self, x): return silu(x)
def _gap_forward(self, x): return global_avg_pool(x)

def patch(model):
    """Replace forwards of nn.GELU, nn.SiLU and nn.AdaptiveAvgPool2d(1) (measured faster than torch). Returns count.
    Replacements are bound methods, so copy.deepcopy(model) copies them correctly."""
    n = 0
    for m in model.modules():
        if hasattr(m, "_h618_train_orig"): continue
        f = None
        if isinstance(m, nn.GELU):
            f = _gelu_forward
        elif isinstance(m, nn.SiLU) and not m.inplace:
            f = _silu_forward
        elif isinstance(m, nn.AdaptiveAvgPool2d) and (m.output_size in (1, (1, 1))):
            f = _gap_forward
        if f is not None:
            m._h618_train_orig = m.forward; m.forward = types.MethodType(f, m); n += 1
    return n

def unpatch(model):
    for m in model.modules():
        if hasattr(m, "_h618_train_orig"):
            m.__dict__.pop("forward", None); del m._h618_train_orig
