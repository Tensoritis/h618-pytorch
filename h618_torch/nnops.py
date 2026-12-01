"""NEON BatchNorm2d(+ReLU) and 2x2 MaxPool2d for the H618 (libh618_ops.so). Training mode only; eval/others fall back.

    from h618_torch import ops
    ops.patch(model)     # fuses BN->ReLU pairs inside nn.Sequential, swaps BatchNorm2d(train) and MaxPool2d(2,2)
    ops.unpatch(model)
"""
import ctypes
import types
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _native
def _load():
    return _native.load("h618_ops", "H618_OPS_LIB") or False
def available(): return bool(_load())
NTHREADS = 4
def _p(t): return ctypes.c_void_p(t.data_ptr()) if t is not None else None

class _BNReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, eps, relu, stash):
        lib = _load(); x = x.contiguous(); N, C, H, W = x.shape
        y = torch.empty_like(x); mean = torch.empty(C); inv = torch.empty(C)
        g = gamma.contiguous() if gamma is not None else None; b = beta.contiguous() if beta is not None else None
        rc = lib.h618_bn_relu_forward(_p(x), _p(g), _p(b), ctypes.c_float(eps), _p(y), _p(mean), _p(inv), N, C, H * W, int(relu), NTHREADS)
        if rc != 0: raise RuntimeError("h618 bn forward failed")
        ctx.save_for_backward(x, y, g, mean, inv); ctx.relu = relu; ctx.has = (gamma is not None, beta is not None)
        stash.append((mean, inv))
        return y

    @staticmethod
    def backward(ctx, dy):
        lib = _load(); x, y, g, mean, inv = ctx.saved_tensors; N, C, H, W = x.shape
        dy = dy.contiguous(); dx = torch.empty_like(x); dg = torch.empty(C); db = torch.empty(C)
        lib.h618_bn_relu_backward(_p(dy), _p(x), _p(y), _p(g), _p(mean), _p(inv), _p(dx), _p(dg), _p(db), N, C, H * W, int(ctx.relu), NTHREADS)
        return dx, (dg if ctx.has[0] else None), (db if ctx.has[1] else None), None, None, None

def bn_relu(x, bn, relu=True):
    """training-mode BatchNorm2d forward with optional fused ReLU; updates running stats like torch."""
    stash = []
    y = _BNReLU.apply(x, bn.weight, bn.bias, bn.eps, relu, stash)
    _update_running(bn, stash[0], x.shape)
    return y

def _update_running(bn, st, shape):
    if bn.running_mean is None or not bn.track_running_stats: return
    with torch.no_grad():
        mean, inv = st; N, C, H, W = shape; M = N * H * W
        var = (1.0 / (inv * inv) - bn.eps) * (M / (M - 1) if M > 1 else 1.0)
        mom = bn.momentum if bn.momentum is not None else 1.0 / float(bn.num_batches_tracked + 1)
        bn.num_batches_tracked += 1
        bn.running_mean.mul_(1 - mom).add_(mean, alpha=mom); bn.running_var.mul_(1 - mom).add_(var, alpha=mom)

def _bn_ok(bn, x):
    return (available() and bn.training and x.dtype == torch.float32 and x.dim() == 4 and x.device.type == "cpu"
            and (bn.weight is not None) == (bn.bias is not None))

class _MaxPool2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        lib = _load(); x = x.contiguous(); N, C, H, W = x.shape
        y = torch.empty(N, C, H // 2, W // 2); ix = torch.empty(N, C, H // 2, W // 2, dtype=torch.uint8)
        lib.h618_maxpool2_forward(_p(x), _p(y), _p(ix), N * C, H, W, NTHREADS)
        ctx.save_for_backward(ix); ctx.shape = x.shape
        return y
    @staticmethod
    def backward(ctx, dy):
        lib = _load(); (ix,) = ctx.saved_tensors; N, C, H, W = ctx.shape
        dx = torch.empty(ctx.shape); dy = dy.contiguous()
        lib.h618_maxpool2_backward(_p(dy), _p(ix), _p(dx), N * C, H, W, NTHREADS)
        return dx

def _mp_ok(m, x):
    k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
    s = m.stride if isinstance(m.stride, int) else (m.stride[0] if m.stride is not None else k)
    pd = m.padding if isinstance(m.padding, int) else m.padding[0]
    return (available() and k == 2 and s == 2 and pd == 0 and m.dilation == 1 and not m.ceil_mode and not m.return_indices
            and x.dtype == torch.float32 and x.dim() == 4 and x.shape[2] >= 2 and x.shape[3] >= 2 and x.device.type == "cpu")

def _bn_forward_impl(self, x, relu):
    if not _bn_ok(self, x):
        y = self._h618_bn_orig(x)
        return F.relu(y) if relu else y
    return bn_relu(x, self, relu)

def _bn_relu_forward(self, x): return _bn_forward_impl(self, x, True)
def _bn_forward(self, x): return _bn_forward_impl(self, x, False)
def _identity_forward(self, x): return x

def _mp_forward(self, x):
    return _MaxPool2.apply(x) if _mp_ok(self, x) else self._h618_mp_orig(x)

def patch(model):
    """returns number of replaced/fused modules. Replacements are bound methods (deepcopy-safe)."""
    n = 0
    mt = types.MethodType
    for parent in model.modules():
        if isinstance(parent, nn.Sequential):
            ch = list(parent._modules.items())
            for i, (name, m) in enumerate(ch):
                if isinstance(m, nn.BatchNorm2d) and not hasattr(m, "_h618_bn_orig") and i + 1 < len(ch) and isinstance(ch[i + 1][1], nn.ReLU):
                    m._h618_bn_orig = m.forward; m.forward = mt(_bn_relu_forward, m)
                    r = ch[i + 1][1]; r._h618_relu_orig = r.forward; r.forward = mt(_identity_forward, r); n += 1
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not hasattr(m, "_h618_bn_orig"):
            m._h618_bn_orig = m.forward; m.forward = mt(_bn_forward, m); n += 1
        elif isinstance(m, nn.MaxPool2d) and not hasattr(m, "_h618_mp_orig"):
            m._h618_mp_orig = m.forward; m.forward = mt(_mp_forward, m); n += 1
    return n

def unpatch(model):
    for m in model.modules():
        for a, b in (("_h618_bn_orig", "forward"), ("_h618_relu_orig", "forward"), ("_h618_mp_orig", "forward")):
            if hasattr(m, a):
                m.__dict__.pop("forward", None); delattr(m, a)
