"""Third batch (libh618_elem3.so): bicubic resize, constant padding, adaptive average pooling, instance norm, and
sigmoid / tanh whose backward uses the saved output instead of recomputing exp. Autograd throughout; torch fallback."""
import ctypes
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _native
from . import elem as _elem

NTHREADS = 4

# set from results/kernels-elem3.txt after measuring on the board
USE = {"sigmoid": False, "tanh": True, "bicubic": True, "pad2d": False, "adaptive_avg_pool": True, "instance_norm": True}


def _load():
    return _native.load("h618_elem3", "H618_ELEM3_LIB") or False


def available():
    return bool(_load())


def _p(t): return ctypes.c_void_p(t.data_ptr()) if t is not None else None
def _ll(n): return ctypes.c_longlong(n)
def _ok(*ts): return available() and all(t.dtype == torch.float32 and t.device.type == "cpu" and t.numel() > 0 for t in ts)


class _ActY(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kind):
        x = x.contiguous(); y = torch.empty_like(x)
        _elem._load().h618_act_fwd(_p(x), _p(y), _ll(x.numel()), kind, ctypes.c_float(0.0), NTHREADS)
        ctx.save_for_backward(y); ctx.kind = kind
        return y

    @staticmethod
    def backward(ctx, dy):
        (y,) = ctx.saved_tensors; dy = dy.contiguous(); dx = torch.empty_like(y)
        _load().h618_act_bwd_y(_p(dy), _p(y), _p(dx), _ll(y.numel()), ctx.kind, NTHREADS)
        return dx, None


def sigmoid(x): return _ActY.apply(x, 0) if _ok(x) and _elem.available() else torch.sigmoid(x)
def tanh(x): return _ActY.apply(x, 1) if _ok(x) and _elem.available() else torch.tanh(x)


class _Bicubic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, oh, ow):
        x = x.contiguous(); N, C, H, W = x.shape; y = torch.empty(N, C, oh, ow)
        _load().h618_bicubic_fwd(_p(x), _p(y), N * C, H, W, oh, ow, NTHREADS); ctx.shape = x.shape
        return y

    @staticmethod
    def backward(ctx, dy):
        N, C, H, W = ctx.shape; dy = dy.contiguous(); dx = torch.empty(ctx.shape)
        _load().h618_bicubic_bwd(_p(dy), _p(dx), N * C, H, W, dy.shape[2], dy.shape[3], NTHREADS)
        return dx, None, None


def resize_bicubic(x, size):
    """F.interpolate(x, size=size, mode='bicubic', align_corners=False)"""
    oh, ow = (size, size) if isinstance(size, int) else tuple(size)
    if _ok(x) and x.dim() == 4:
        return _Bicubic.apply(x, oh, ow)
    return F.interpolate(x, size=(oh, ow), mode="bicubic", align_corners=False)


class _Pad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pads, value):
        pl, pr, pt, pb = pads; x = x.contiguous(); N, C, H, W = x.shape; y = torch.empty(N, C, H + pt + pb, W + pl + pr)
        _load().h618_pad2d_fwd(_p(x), _p(y), N * C, H, W, pt, pb, pl, pr, ctypes.c_float(value), NTHREADS); ctx.shape, ctx.pads = x.shape, pads
        return y

    @staticmethod
    def backward(ctx, dy):
        pl, pr, pt, pb = ctx.pads; N, C, H, W = ctx.shape; dy = dy.contiguous(); dx = torch.empty(ctx.shape)
        _load().h618_pad2d_bwd(_p(dy), _p(dx), N * C, H, W, pt, pb, pl, pr, NTHREADS)
        return dx, None, None


def pad2d(x, pads, value=0.0):
    """F.pad(x, (left, right, top, bottom), value=value) for non-negative pads on a 4-D tensor."""
    if _ok(x) and x.dim() == 4 and len(pads) == 4 and min(pads) >= 0:
        return _Pad.apply(x, tuple(int(p) for p in pads), float(value))
    return F.pad(x, pads, value=value)


class _Adaptive(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, oh, ow):
        x = x.contiguous(); N, C, H, W = x.shape; y = torch.empty(N, C, oh, ow)
        _load().h618_adaptive_avg_fwd(_p(x), _p(y), N * C, H, W, oh, ow, NTHREADS); ctx.shape = x.shape
        return y

    @staticmethod
    def backward(ctx, dy):
        N, C, H, W = ctx.shape; dy = dy.contiguous(); dx = torch.empty(ctx.shape)
        _load().h618_adaptive_avg_bwd(_p(dy), _p(dx), N * C, H, W, dy.shape[2], dy.shape[3], NTHREADS)
        return dx, None, None


def adaptive_avg_pool2d(x, size):
    oh, ow = (size, size) if isinstance(size, int) else tuple(size)
    if _ok(x) and x.dim() == 4 and oh is not None and ow is not None:
        return _Adaptive.apply(x, oh, ow)
    return F.adaptive_avg_pool2d(x, size)


def instance_norm(x, weight=None, bias=None, eps=1e-5):
    """F.instance_norm without running statistics, via group_norm with one group per channel (2.4x faster forward here)."""
    if x.dim() < 3 or x.shape[1] < 1:
        return F.instance_norm(x, None, None, weight, bias, True, 0.1, eps)
    return F.group_norm(x, x.shape[1], weight, bias, eps)


def _f_sig(self, x): return sigmoid(x)
def _f_tanh(self, x): return tanh(x)
def _f_ada(self, x): return adaptive_avg_pool2d(x, self.output_size)
def _f_in(self, x): return instance_norm(x, self.weight, self.bias, self.eps)
def _f_pad(self, x): return pad2d(x, self.padding, getattr(self, "value", 0.0))
def _f_up(self, x): return resize_bicubic(x, tuple(int(round(s * f)) for s, f in zip(x.shape[2:], (self.scale_factor,) * 2)) if self.size is None else self.size)


def _plan(m):
    t = type(m)
    if t is nn.Sigmoid: return "sigmoid", _f_sig
    if t is nn.Tanh: return "tanh", _f_tanh
    if t is nn.AdaptiveAvgPool2d and m.output_size not in (1, (1, 1)) and m.output_size is not None and None not in (m.output_size if isinstance(m.output_size, tuple) else (m.output_size,)):
        return "adaptive_avg_pool", _f_ada
    if t is nn.InstanceNorm2d and not m.track_running_stats:
        return "instance_norm", _f_in
    if t in (nn.ConstantPad2d, nn.ZeroPad2d) and len(m.padding) == 4 and min(m.padding) >= 0:
        return "pad2d", _f_pad
    if t is nn.Upsample and m.mode == "bicubic" and not m.align_corners and (m.size is not None or m.scale_factor is not None):
        return "bicubic", _f_up
    return None


def patch(model):
    """Swap in the kernels for supported modules whose op is enabled in USE. Returns the number patched."""
    if not available():
        return 0
    n = 0
    for m in model.modules():
        if hasattr(m, "_h618_elem3_orig"):
            continue
        plan = _plan(m)
        if plan is None or not USE.get(plan[0], False):
            continue
        m._h618_elem3_orig = m.forward; m.forward = types.MethodType(plan[1], m); n += 1
    return n


def unpatch(model):
    for m in model.modules():
        if hasattr(m, "_h618_elem3_orig"):
            m.__dict__.pop("forward", None); del m._h618_elem3_orig


# ---------------------------------------------------------------------------------------------- data loading
def augment_u8(images, crop=None, pad=0, flip_p=0.0, mean=(0.0,), std=(1.0,), nhwc=False, generator=None, scale255=True):
    """Random crop (with zero padding) + horizontal flip + (x/255 - mean)/std for a uint8 batch, in one pass.
    images: uint8 [N,C,H,W] (or [N,H,W,C] with nhwc=True). crop: output (h, w), default = input size.
    Same as torchvision's RandomCrop(crop, padding=pad) -> RandomHorizontalFlip(flip_p) -> ToTensor -> Normalize, per image.
    Returns float32 [N,C,h,w]."""
    if nhwc:
        N, H, W, C = images.shape
    else:
        N, C, H, W = images.shape
    oh, ow = (H, W) if crop is None else ((crop, crop) if isinstance(crop, int) else tuple(crop))
    dy = torch.randint(0, H + 2 * pad - oh + 1, (N,), generator=generator, dtype=torch.int32)
    dx = torch.randint(0, W + 2 * pad - ow + 1, (N,), generator=generator, dtype=torch.int32)
    flip = (torch.rand(N, generator=generator) < flip_p).to(torch.uint8)
    m = torch.as_tensor(mean, dtype=torch.float32).expand(C).contiguous(); s = torch.as_tensor(std, dtype=torch.float32).expand(C).contiguous()
    scale = (1.0 / ((255.0 if scale255 else 1.0) * s)).contiguous(); bias = (-m / s).contiguous()
    if not available() or images.dtype != torch.uint8:
        return _augment_ref(images, oh, ow, pad, dy, dx, flip, scale, bias, nhwc)
    images = images.contiguous(); out = torch.empty(N, C, oh, ow)
    rc = _load().h618_augment_u8(ctypes.c_void_p(images.data_ptr()), _p(out), N, C, H, W, oh, ow, pad, _p(dy), _p(dx), _p(flip), _p(scale), _p(bias), int(nhwc), NTHREADS)
    if rc != 0:
        raise RuntimeError("augment_u8 failed (%d)" % rc)
    return out


def _augment_ref(images, oh, ow, pad, dy, dx, flip, scale, bias, nhwc):
    """Plain torch implementation (also the test oracle)."""
    x = images.permute(0, 3, 1, 2) if nhwc else images
    N, C, H, W = x.shape
    xp = F.pad(x.float(), (pad, pad, pad, pad))
    out = torch.empty(N, C, oh, ow)
    for n in range(N):
        im = xp[n, :, int(dy[n]):int(dy[n]) + oh, int(dx[n]):int(dx[n]) + ow]
        out[n] = im.flip(-1) if flip[n] else im
    return out * scale.view(1, -1, 1, 1) + bias.view(1, -1, 1, 1)


class U8Loader:
    """Batches from uint8 image tensors with the crop/flip/normalize fused into one NEON pass.

        loader = U8Loader(images_u8, labels, batch_size=128, shuffle=True, crop=32, pad=4, flip_p=0.5,
                          mean=(0.4914, 0.4822, 0.4465), std=(0.247, 0.243, 0.261))
        for xb, yb in loader: ...        # xb float32 [B,3,32,32], yb int64

    Picking the batch rows is one index_select on the uint8 data (4x less memory traffic than float), and the
    augmentation is the only pass over the pixels. prefetch=True builds the next batch on a helper thread."""

    def __init__(self, images, labels, batch_size, shuffle=True, crop=None, pad=0, flip_p=0.0, mean=(0.0,), std=(1.0,), nhwc=False, drop_last=False,
                 prefetch=False, generator=None):
        assert images.dtype == torch.uint8 and len(images) == len(labels)
        self.images, self.labels, self.bs, self.shuffle, self.drop_last, self.prefetch = images, labels, batch_size, shuffle, drop_last, prefetch
        self.kw = dict(crop=crop, pad=pad, flip_p=flip_p, mean=mean, std=std, nhwc=nhwc, generator=generator); self.gen = generator

    def __len__(self):
        n = len(self.images)
        return n // self.bs if self.drop_last else (n + self.bs - 1) // self.bs

    def _batches(self):
        n = len(self.images); order = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.bs):
            idx = order[i:i + self.bs]
            if len(idx) < self.bs and self.drop_last:
                return
            yield augment_u8(self.images.index_select(0, idx), **self.kw), self.labels.index_select(0, idx)

    def __iter__(self):
        if not self.prefetch:
            yield from self._batches(); return
        import queue, threading
        q = queue.Queue(maxsize=2); done = object()
        def work():
            try:
                for b in self._batches(): q.put(b)
            finally:
                q.put(done)
        t = threading.Thread(target=work, daemon=True); t.start()
        while True:
            b = q.get()
            if b is done:
                return
            yield b
