"""NEON convolution for the H618 (Cortex-A53). Drop-in for nn.Conv2d / F.conv2d on CPU float32.

Uses libh618_conv.so (hand-written 12x8 NEON implicit GEMM + depthwise kernels) only for shapes where it
was measured faster than torch (oneDNN on or off); everything else falls back to torch untouched.

    from h618_torch import conv
    conv.patch(model)          # swap eligible nn.Conv2d forwards
    conv.unpatch(model)
"""
import ctypes
import types
import torch
import torch.nn.functional as F

from . import _native
def _load():
    return _native.load("h618_conv", "H618_CONV_LIB") or False

def available():
    return bool(_load())

NTHREADS = 4
_P = ctypes.c_void_p
def _ptr(t): return ctypes.c_void_p(t.data_ptr()) if t is not None else None

def _dense_ok(K, stride, kind):
    """kind: 'fwd' or 'bwd'. K = Cin*KH*KW. Thresholds from job 081/082 measurements."""
    if K > 1152: return False                   # deep layers: oneDNN wins
    if kind == "bwd" and stride != (1, 1): return False   # strided backward lost to torch
    return True

def eligible(x, w, stride, padding, dilation, groups):
    if not available() or x.dtype != torch.float32 or w.dtype != torch.float32 or x.dim() != 4: return None
    if x.device.type != "cpu" or tuple(dilation) != (1, 1): return None
    if isinstance(padding, str): return None
    Cout, cg, KH, KW = w.shape
    C = x.shape[1]
    if groups == 1:
        if KH * KW == 1: return None            # 1x1: oneDNN/gemm is faster
        return "dense" if _dense_ok(cg * KH * KW, tuple(stride), "fwd") else None
    if groups == C and Cout == C and cg == 1 and KH == KW and KH == 3: return "dw"   # 5x5 fwd measured 0.83x
    return None

class _Conv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, stride, padding, kind):
        lib = _load()
        x = x.contiguous(); w = w.contiguous()
        N, Cin, H, W = x.shape; Cout, cg, KH, KW = w.shape
        sh, sw = stride; ph, pw = padding
        OH = (H + 2 * ph - KH) // sh + 1; OW = (W + 2 * pw - KW) // sw + 1
        out = torch.empty(N, Cout, OH, OW)
        bb = b.contiguous() if b is not None else None
        if kind == "dense":
            rc = lib.h618conv_forward(_ptr(x), _ptr(w), _ptr(bb), _ptr(out), N, Cin, H, W, Cout, KH, KW, sh, sw, ph, pw, 1, 1, 0, NTHREADS)
        else:
            rc = lib.h618dw_forward(_ptr(x), _ptr(w), _ptr(bb), _ptr(out), N, Cin, H, W, KH, KW, sh, sw, ph, pw, 0, NTHREADS)
        if rc != 0:
            return F.conv2d(x, w, b, stride, padding, 1, 1 if kind == "dense" else Cin)
        ctx.save_for_backward(x, w); ctx.cfg = (stride, padding, kind, b is not None)
        return out

    @staticmethod
    def backward(ctx, dy):
        lib = _load(); x, w = ctx.saved_tensors; stride, padding, kind, hasb = ctx.cfg
        dy = dy.contiguous()
        N, Cin, H, W = x.shape; Cout, cg, KH, KW = w.shape; OH, OW = dy.shape[2:]
        sh, sw = stride; ph, pw = padding
        need = ctx.needs_input_grad
        dx = dw = db = None
        use = kind == "dw" or _dense_ok(Cin * KH * KW, stride, "bwd")
        if use:
            if need[0]:
                dx = torch.empty_like(x)
                rc = (lib.h618conv_backward_input(_ptr(dy), _ptr(w), _ptr(dx), N, Cin, H, W, Cout, KH, KW, sh, sw, ph, pw, 1, 1, OH, OW, NTHREADS)
                      if kind == "dense" else
                      lib.h618dw_backward_input(_ptr(dy), _ptr(w), _ptr(dx), N, Cin, H, W, KH, KW, sh, sw, ph, pw, OH, OW, NTHREADS))
                if rc != 0: use = False
            if use and need[1]:
                dw = torch.empty_like(w)
                rc = (lib.h618conv_backward_weight(_ptr(x), _ptr(dy), _ptr(dw), N, Cin, H, W, Cout, KH, KW, sh, sw, ph, pw, 1, 1, OH, OW, NTHREADS)
                      if kind == "dense" else
                      lib.h618dw_backward_weight(_ptr(x), _ptr(dy), _ptr(dw), N, Cin, H, W, KH, KW, sh, sw, ph, pw, OH, OW, NTHREADS))
                if rc != 0: use = False
        if not use:
            g = 1 if kind == "dense" else Cin
            dx, dw, _ = torch.ops.aten.convolution_backward(dy, x, w, None, list(stride), list(padding), [1, 1], False, [0, 0], g,
                                                            [need[0], need[1], False])
        if hasb and need[2]:
            db = dy.sum((0, 2, 3))
        return dx, dw, db, None, None, None

def conv2d(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    st = (stride, stride) if isinstance(stride, int) else tuple(stride)
    pd = (padding, padding) if isinstance(padding, int) else padding
    dl = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
    kind = eligible(x, w, st, pd, dl, groups)
    if kind is None:
        return F.conv2d(x, w, b, stride, padding, dilation, groups)
    return _Conv.apply(x, w, b, st, tuple(pd), kind)

def _conv_forward(self, x):
    return conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

def patch(model):
    """Replace forward of eligible nn.Conv2d modules (zero padding only). Returns count patched.
    The replacement is a bound method, so copy.deepcopy(model) copies it correctly."""
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d) and m.padding_mode == "zeros" and not isinstance(m.padding, str) and not hasattr(m, "_h618_orig"):
            m._h618_orig = m.forward
            m.forward = types.MethodType(_conv_forward, m)
            n += 1
    return n

def unpatch(model):
    for m in model.modules():
        if hasattr(m, "_h618_orig"):
            m.__dict__.pop("forward", None); del m._h618_orig
