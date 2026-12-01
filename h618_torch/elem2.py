"""More NEON ops for the H618 (libh618_elem2.so): fast random numbers, transpose, pixel shuffle, 3x3 average pool,
SwiGLU, RMSNorm, masked_fill, cosine similarity, exp/log/sqrt, sort, gather and bilinear resize to any size.
Drop-in functions with autograd; anything unsupported goes to torch. See `elem.py` for the first batch."""
import ctypes
import torch
import torch.nn.functional as F

from . import _native

NTHREADS = 4


def _load():
    return _native.load("h618_elem2", "H618_ELEM2_LIB") or False


def available():
    return bool(_load())


def _p(t): return ctypes.c_void_p(t.data_ptr()) if t is not None else None
def _ll(n): return ctypes.c_longlong(n)
def _ok(*ts): return available() and all(t.dtype == torch.float32 and t.device.type == "cpu" and t.numel() > 0 for t in ts)


# ---------------------------------------------------------------------------------------------- exp / log / sqrt
class _Unary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kind):
        x = x.contiguous(); y = torch.empty_like(x)
        _load().h618_unary_fwd(_p(x), _p(y), _ll(x.numel()), kind, NTHREADS)
        ctx.save_for_backward(x, y); ctx.kind = kind
        return y

    @staticmethod
    def backward(ctx, dy):
        x, y = ctx.saved_tensors; dy = dy.contiguous(); dx = torch.empty_like(x)
        _load().h618_unary_bwd(_p(dy), _p(x), _p(y), _p(dx), _ll(x.numel()), ctx.kind, NTHREADS)
        return dx, None


# Measured against torch on the board (results/kernels-elem2.txt): exp 0.82x, log 0.79x, sqrt 1.03x and gather 0.67x were NOT faster.
# They stay available here (and tested), but nothing should call them for speed.
def exp(x): return _Unary.apply(x, 0) if _ok(x) else torch.exp(x)
def log(x): return _Unary.apply(x, 1) if _ok(x) else torch.log(x)
def sqrt(x): return _Unary.apply(x, 2) if _ok(x) else torch.sqrt(x)


# ---------------------------------------------------------------------------------------------- random numbers
def _seed(generator=None):
    return int(torch.randint(0, 2 ** 62, (1,), generator=generator).item())


def _rand(shape, kind, p=0.0, generator=None):
    out = torch.empty(*shape)
    if out.numel():
        _load().h618_random(_p(out), _ll(out.numel()), kind, ctypes.c_float(p), ctypes.c_uint64(_seed(generator)), NTHREADS)
    return out


def rand(*shape, generator=None):
    """torch.rand: uniform [0, 1). Own generator seeded from torch's, so manual_seed reproduces runs; the numbers differ from torch's."""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
        shape = tuple(shape[0])
    return _rand(shape, 0, generator=generator) if available() else torch.rand(*shape, generator=generator)


def randn(*shape, generator=None):
    """torch.randn: standard normal (Box-Muller), same caveat as rand."""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
        shape = tuple(shape[0])
    return _rand(shape, 1, generator=generator) if available() else torch.randn(*shape, generator=generator)


def bernoulli(shape, p=0.5, generator=None):
    """Tensor of 0./1. with P(1) = p."""
    return _rand(tuple(shape), 2, p=float(p), generator=generator) if available() else (torch.rand(*shape, generator=generator) < p).float()


# ---------------------------------------------------------------------------------------------- transpose / pixel shuffle
def transpose_contiguous(x):
    """x.transpose(-1, -2).contiguous()"""
    if not (_ok(x) and x.dim() >= 2 and not x.requires_grad):
        return x.transpose(-1, -2).contiguous()
    x = x.contiguous(); R, C = x.shape[-2:]; B = x.numel() // (R * C); y = torch.empty(*x.shape[:-2], C, R)
    _load().h618_transpose(_p(x), _p(y), B, R, C, NTHREADS)
    return y


class _Shuffle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, inverse):
        x = x.contiguous()
        if inverse:
            N, C, H, W = x.shape; Co, Ho, Wo = C * r * r, H // r, W // r; out = torch.empty(N, Co, Ho, Wo)
            _load().h618_pixel_shuffle(_p(x), _p(out), N, C, Ho, Wo, r, 1, NTHREADS)
        else:
            N, C, H, W = x.shape; Co = C // (r * r); out = torch.empty(N, Co, H * r, W * r)
            _load().h618_pixel_shuffle(_p(x), _p(out), N, Co, H, W, r, 0, NTHREADS)
        ctx.r, ctx.inverse = r, inverse
        return out

    @staticmethod
    def backward(ctx, dy):
        return _Shuffle.apply(dy, ctx.r, not ctx.inverse), None, None


def pixel_shuffle(x, r):
    return _Shuffle.apply(x, r, False) if _ok(x) and x.dim() == 4 and x.shape[1] % (r * r) == 0 else F.pixel_shuffle(x, r)


def pixel_unshuffle(x, r):
    return _Shuffle.apply(x, r, True) if _ok(x) and x.dim() == 4 and x.shape[2] % r == 0 and x.shape[3] % r == 0 else F.pixel_unshuffle(x, r)


# ---------------------------------------------------------------------------------------------- 3x3 average pool, stride 1, pad 1
class _Box3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous(); N, C, H, W = x.shape; y = torch.empty_like(x)
        _load().h618_box3(_p(x), _p(y), N * C, H, W, NTHREADS)
        return y

    @staticmethod
    def backward(ctx, dy):
        return _Box3.apply(dy)          # the operator is symmetric, so it is its own adjoint


def avg_pool3_same(x):
    """F.avg_pool2d(x, 3, 1, 1) (zero padding counted, as torch does by default)."""
    return _Box3.apply(x) if _ok(x) and x.dim() == 4 else F.avg_pool2d(x, 3, 1, 1)


# ---------------------------------------------------------------------------------------------- SwiGLU, RMSNorm
class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        a = a.contiguous(); b = b.contiguous(); y = torch.empty_like(a)
        _load().h618_swiglu_fwd(_p(a), _p(b), _p(y), _ll(a.numel()), NTHREADS)
        ctx.save_for_backward(a, b)
        return y

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors; g = g.contiguous(); da = torch.empty_like(a); db = torch.empty_like(b)
        _load().h618_swiglu_bwd(_p(g), _p(a), _p(b), _p(da), _p(db), _ll(a.numel()), NTHREADS)
        return da, db


def swiglu(a, b):
    """F.silu(a) * b"""
    return _SwiGLU.apply(a, b) if _ok(a, b) and a.shape == b.shape else F.silu(a) * b


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        x = x.contiguous(); w = w.contiguous(); D = x.shape[-1]; R = x.numel() // D; y = torch.empty_like(x); inv = torch.empty(R)
        _load().h618_rmsnorm_fwd(_p(x), _p(w), _p(y), _p(inv), R, D, ctypes.c_float(eps), NTHREADS)
        ctx.save_for_backward(x, w, inv)
        return y

    @staticmethod
    def backward(ctx, g):
        x, w, inv = ctx.saved_tensors; D = x.shape[-1]; R = x.numel() // D; g = g.contiguous(); dx = torch.empty_like(x); dw = torch.empty(D)
        _load().h618_rmsnorm_bwd(_p(g), _p(x), _p(w), _p(inv), _p(dx), _p(dw), R, D, NTHREADS)
        return dx, dw, None


def rms_norm(x, weight, eps=1e-6):
    """x * rsqrt(mean(x^2, -1) + eps) * weight"""
    if _ok(x, weight) and weight.dim() == 1 and weight.shape[0] == x.shape[-1]:
        return _RMS.apply(x, weight, float(eps))
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


# ---------------------------------------------------------------------------------------------- masked_fill
class _Mask(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, value):
        x = x.contiguous(); mask = mask.contiguous(); y = torch.empty_like(x)
        _load().h618_masked_fill(_p(x), ctypes.c_void_p(mask.data_ptr()), _ll(mask.numel()), ctypes.c_float(value), _p(y), _ll(x.numel()), NTHREADS)
        ctx.save_for_backward(mask)
        return y

    @staticmethod
    def backward(ctx, g):
        (mask,) = ctx.saved_tensors; g = g.contiguous(); dx = torch.empty_like(g)
        _load().h618_masked_fill(_p(g), ctypes.c_void_p(mask.data_ptr()), _ll(mask.numel()), ctypes.c_float(0.0), _p(dx), _ll(g.numel()), NTHREADS)
        return dx, None, None


def masked_fill(x, mask, value):
    """x.masked_fill(mask, value) for a mask of x's own shape (a broadcast mask measured slower than torch, so it goes to torch)."""
    if _ok(x) and mask.dtype == torch.bool and mask.shape == x.shape and not isinstance(value, torch.Tensor):
        return _Mask.apply(x, mask, float(value))
    return x.masked_fill(mask, value)


# ---------------------------------------------------------------------------------------------- cosine similarity
class _Cos(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, eps):
        a = a.contiguous(); b = b.contiguous(); D = a.shape[-1]; R = a.numel() // D
        out = torch.empty(R); na = torch.empty(R); nb = torch.empty(R)
        _load().h618_cosine_fwd(_p(a), _p(b), _p(out), _p(na), _p(nb), R, D, ctypes.c_float(eps), NTHREADS)
        ctx.save_for_backward(a, b, out, na, nb); ctx.eps = eps
        return out.view(a.shape[:-1])

    @staticmethod
    def backward(ctx, g):
        a, b, out, na, nb = ctx.saved_tensors; D = a.shape[-1]; R = a.numel() // D
        g = g.contiguous(); da = torch.empty_like(a); db = torch.empty_like(b)
        _load().h618_cosine_bwd(_p(g), _p(a), _p(b), _p(out), _p(na), _p(nb), ctypes.c_float(ctx.eps), _p(da), _p(db), R, D, NTHREADS)
        return da, db, None


def cosine_similarity(a, b, dim=-1, eps=1e-8):
    if _ok(a, b) and a.shape == b.shape and dim in (-1, a.dim() - 1):
        return _Cos.apply(a, b, float(eps))
    return F.cosine_similarity(a, b, dim, eps)


# ---------------------------------------------------------------------------------------------- sort, gather
def sort(x, dim=-1, descending=False):
    """torch.sort along the last dimension -> (values, indices). Values are differentiable."""
    if not (_ok(x) and x.dim() >= 1 and dim in (-1, x.dim() - 1)) or x.requires_grad:
        return torch.sort(x, dim, descending)
    x = x.contiguous(); D = x.shape[-1]; R = x.numel() // D; v = torch.empty_like(x); i = torch.empty(x.shape, dtype=torch.int64)
    _load().h618_sort_rows(_p(x), _p(v), _p(i), R, D, int(descending), NTHREADS)
    return v, i


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, idx):
        src = src.contiguous(); idx = idx.contiguous(); D, J = src.shape[-1], idx.shape[-1]; R = src.numel() // D
        out = torch.empty(idx.shape)
        if _load().h618_gather_last(_p(src), _p(idx), _p(out), _ll(R), D, J, NTHREADS) != 0:
            raise RuntimeError("gather(): index out of range")
        ctx.save_for_backward(idx); ctx.shape = src.shape
        return out

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors; D, J = ctx.shape[-1], idx.shape[-1]; R = idx.numel() // J; g = g.contiguous(); d = torch.empty(ctx.shape)
        _load().h618_scatter_add_last(_p(g), _p(idx), _p(d), _ll(R), D, J, NTHREADS)
        return d, None


def gather(src, dim, idx):
    """src.gather(-1, idx) (last dimension; idx must match src in every other dimension)."""
    if _ok(src) and idx.dtype == torch.int64 and idx.numel() > 0 and dim in (-1, src.dim() - 1) and idx.dim() == src.dim() and idx.shape[:-1] == src.shape[:-1]:
        return _Gather.apply(src, idx)
    return src.gather(dim, idx)


# ---------------------------------------------------------------------------------------------- bilinear resize to a given size
class _Resize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, oh, ow):
        x = x.contiguous(); N, C, H, W = x.shape; y = torch.empty(N, C, oh, ow)
        _load().h618_resize_bilinear_fwd(_p(x), _p(y), N * C, H, W, oh, ow, NTHREADS)
        ctx.shape = x.shape
        return y

    @staticmethod
    def backward(ctx, dy):
        N, C, H, W = ctx.shape; dy = dy.contiguous(); dx = torch.empty(ctx.shape)
        _load().h618_resize_bilinear_bwd(_p(dy), _p(dx), N * C, H, W, dy.shape[2], dy.shape[3], NTHREADS)
        return dx, None, None


def resize_bilinear(x, size):
    """F.interpolate(x, size=size, mode='bilinear', align_corners=False)"""
    oh, ow = (size, size) if isinstance(size, int) else tuple(size)
    if _ok(x) and x.dim() == 4:
        return _Resize.apply(x, oh, ow)
    return F.interpolate(x, size=(oh, ow), mode="bilinear", align_corners=False)
