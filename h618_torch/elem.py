"""NEON kernels for the many small PyTorch ops that run far below memory bandwidth on the H618's Cortex-A53
(libh618_elem.so). Every function is a drop-in for its torch counterpart (same outputs and gradients to float
rounding) and falls back to torch for anything it does not cover. `patch(model)` swaps in the module forwards
for the ops that were measured faster than torch (see USE).

    from h618_torch import elem
    y = elem.softmax(x)                    # or elem.mish, elem.dropout, elem.bce_with_logits, ...
    elem.patch(model)                      # nn.Mish / nn.Dropout / nn.Embedding / nn.BatchNorm1d / losses / ...
    opt = elem.AdamW(model.parameters(), lr=1e-3)       # same numbers as torch.optim.AdamW
    norm = elem.clip_grad_norm_(model.parameters(), 1.0)
"""
import ctypes
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _native

NTHREADS = 4


def _load():
    return _native.load("h618_elem", "H618_ELEM_LIB") or False


def available():
    return bool(_load())


# ops patch() will take over. Set from the measurements in results/kernels-elem.txt: False = torch was as fast or faster.
USE = {
    "sigmoid": False, "tanh": False, "leaky_relu": False, "hardswish": False, "softplus": False, "softmax": False, "embedding": False,
    "elu": True, "mish": True, "log_softmax": True, "dropout": True, "mse_loss": True, "l1_loss": True, "smooth_l1_loss": True,
    "bce_with_logits": True, "avg_pool2": True, "max_pool": True, "upsample_nearest2": True, "upsample_bilinear2": True,
    "batch_norm1d": True, "conv_transpose2x2": True}


def _p(t): return ctypes.c_void_p(t.data_ptr()) if t is not None else None
def _f32(*ts): return all(t.dtype == torch.float32 and t.device.type == "cpu" for t in ts)
def _grad_wanted(*ts): return torch.is_grad_enabled() and any(t.requires_grad for t in ts)
def _ok(*ts): return available() and _f32(*ts) and all(t.numel() > 0 for t in ts)
def _ll(n): return ctypes.c_longlong(n)


# ---------------------------------------------------------------------------------------------- activations
_KIND = {"sigmoid": 0, "tanh": 1, "leaky_relu": 2, "elu": 3, "hardswish": 4, "mish": 5, "softplus": 6}


class _Act(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kind, a):
        x = x.contiguous(); y = torch.empty_like(x)
        _load().h618_act_fwd(_p(x), _p(y), _ll(x.numel()), kind, ctypes.c_float(a), NTHREADS)
        ctx.save_for_backward(x); ctx.kind, ctx.a = kind, a
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors; dy = dy.contiguous(); dx = torch.empty_like(x)
        _load().h618_act_bwd(_p(dy), _p(x), _p(dx), _ll(x.numel()), ctx.kind, ctypes.c_float(ctx.a), NTHREADS)
        return dx, None, None


def _act(name, x, a, fallback):
    return _Act.apply(x, _KIND[name], float(a)) if _ok(x) else fallback()


def sigmoid(x): return _act("sigmoid", x, 0.0, lambda: torch.sigmoid(x))
def tanh(x): return _act("tanh", x, 0.0, lambda: torch.tanh(x))
def leaky_relu(x, negative_slope=0.01): return _act("leaky_relu", x, negative_slope, lambda: F.leaky_relu(x, negative_slope))
def elu(x, alpha=1.0): return _act("elu", x, alpha, lambda: F.elu(x, alpha))
def hardswish(x): return _act("hardswish", x, 0.0, lambda: F.hardswish(x))
def mish(x): return _act("mish", x, 0.0, lambda: F.mish(x))


def softplus(x, beta=1.0, threshold=20.0):
    if beta != 1.0 or threshold != 20.0:
        return F.softplus(x, beta, threshold)
    return _act("softplus", x, 0.0, lambda: F.softplus(x))


# ---------------------------------------------------------------------------------------------- softmax
class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, log_out):
        x = x.contiguous(); D = x.shape[-1]; y = torch.empty_like(x)
        _load().h618_softmax_fwd(_p(x), _p(y), x.numel() // D, D, int(log_out), NTHREADS)
        ctx.save_for_backward(y); ctx.log_out = log_out
        return y

    @staticmethod
    def backward(ctx, dy):
        (y,) = ctx.saved_tensors; D = y.shape[-1]; dy = dy.contiguous(); dx = torch.empty_like(y)
        _load().h618_softmax_bwd(_p(dy), _p(y), _p(dx), y.numel() // D, D, int(ctx.log_out), NTHREADS)
        return dx, None


def softmax(x, dim=-1):
    if _ok(x) and x.dim() >= 1 and dim in (-1, x.dim() - 1):
        return _Softmax.apply(x, False)
    return F.softmax(x, dim)


def log_softmax(x, dim=-1):
    if _ok(x) and x.dim() >= 1 and dim in (-1, x.dim() - 1):
        return _Softmax.apply(x, True)
    return F.log_softmax(x, dim)


# ---------------------------------------------------------------------------------------------- dropout
class _Dropout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, seed):
        x = x.contiguous(); y = torch.empty_like(x)
        _load().h618_dropout(_p(x), _p(y), _ll(x.numel()), ctypes.c_float(p), ctypes.c_uint64(seed), NTHREADS)
        ctx.p, ctx.seed = p, seed
        return y

    @staticmethod
    def backward(ctx, dy):
        dy = dy.contiguous(); dx = torch.empty_like(dy)     # the mask depends only on (seed, element index): same call, same mask
        _load().h618_dropout(_p(dy), _p(dx), _ll(dy.numel()), ctypes.c_float(ctx.p), ctypes.c_uint64(ctx.seed), NTHREADS)
        return dx, None, None


def dropout(x, p=0.5, training=True):
    """Same distribution as F.dropout. The mask is drawn from our own generator, seeded from torch's, so
    torch.manual_seed still makes runs reproducible (but the numbers differ from torch's own dropout)."""
    if not training or p <= 0.0 or p >= 1.0 or not _ok(x):
        return F.dropout(x, p, training)
    seed = int(torch.randint(0, 2 ** 62, (1,)).item())
    return _Dropout.apply(x, float(p), seed)


# ---------------------------------------------------------------------------------------------- losses (mean reduction)
_LOSS = {"mse": 0, "l1": 1, "bce": 2, "smooth_l1": 3}


class _Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, t, kind):
        x = x.contiguous(); t = t.contiguous(); g = torch.empty_like(x); loss = ctypes.c_double(0.0)
        _load().h618_loss(_p(x), _p(t), _p(g), ctypes.byref(loss), _ll(x.numel()), kind, NTHREADS)
        ctx.save_for_backward(g)
        return torch.tensor(loss.value, dtype=torch.float32)

    @staticmethod
    def backward(ctx, go):
        (g,) = ctx.saved_tensors
        return g * go, None, None


def _loss(kind, x, t, fallback):
    if _ok(x, t) and x.shape == t.shape and not t.requires_grad and _grad_wanted(x):
        return _Loss.apply(x, t, _LOSS[kind])
    return fallback()


def mse_loss(x, t): return _loss("mse", x, t, lambda: F.mse_loss(x, t))
def l1_loss(x, t): return _loss("l1", x, t, lambda: F.l1_loss(x, t))
def bce_with_logits(x, t): return _loss("bce", x, t, lambda: F.binary_cross_entropy_with_logits(x, t))
def smooth_l1_loss(x, t): return _loss("smooth_l1", x, t, lambda: F.smooth_l1_loss(x, t))


# ---------------------------------------------------------------------------------------------- pooling
class _AvgPool2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous(); N, C, H, W = x.shape; y = torch.empty(N, C, H // 2, W // 2)
        _load().h618_avgpool2_fwd(_p(x), _p(y), N * C, H, W, NTHREADS); ctx.shape = x.shape
        return y

    @staticmethod
    def backward(ctx, dy):
        N, C, H, W = ctx.shape; dy = dy.contiguous(); dx = torch.empty(ctx.shape)
        _load().h618_avgpool2_bwd(_p(dy), _p(dx), N * C, H, W, NTHREADS)
        return dx


def avg_pool2(x):
    """F.avg_pool2d(x, 2) (stride 2, no padding)."""
    if _ok(x) and x.dim() == 4 and x.shape[2] >= 2 and x.shape[3] >= 2:
        return _AvgPool2.apply(x)
    return F.avg_pool2d(x, 2)


class _MaxPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, K, S, P):
        x = x.contiguous(); N, C, H, W = x.shape
        OH = (H + 2 * P - K) // S + 1; OW = (W + 2 * P - K) // S + 1
        y = torch.empty(N, C, OH, OW); idx = torch.empty(N, C, OH, OW, dtype=torch.int32)
        _load().h618_maxpool_fwd(_p(x), _p(y), _p(idx), N * C, H, W, K, S, P, OH, OW, NTHREADS)
        ctx.save_for_backward(idx); ctx.shape = x.shape
        return y

    @staticmethod
    def backward(ctx, dy):
        (idx,) = ctx.saved_tensors; N, C, H, W = ctx.shape; dy = dy.contiguous(); dx = torch.empty(ctx.shape)
        _load().h618_maxpool_bwd(_p(dy), _p(idx), _p(dx), N * C, H, W, dy.shape[2], dy.shape[3], NTHREADS)
        return dx, None, None, None


def max_pool(x, kernel_size, stride=None, padding=0):
    """F.max_pool2d for square windows (no dilation, floor mode)."""
    k = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
    s = stride if isinstance(stride, int) else (stride[0] if stride else k)
    p = padding if isinstance(padding, int) else padding[0]
    if (_ok(x) and x.dim() == 4 and (kernel_size if isinstance(kernel_size, int) else kernel_size[0] == kernel_size[1]) and 2 * p <= k
            and x.shape[2] + 2 * p >= k and x.shape[3] + 2 * p >= k):
        return _MaxPool.apply(x, k, s, p)
    return F.max_pool2d(x, kernel_size, stride, padding)


# ---------------------------------------------------------------------------------------------- upsampling x2
class _Up(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bilinear):
        x = x.contiguous(); N, C, H, W = x.shape; y = torch.empty(N, C, 2 * H, 2 * W); lib = _load()
        (lib.h618_up_bilinear2_fwd if bilinear else lib.h618_up_nearest2_fwd)(_p(x), _p(y), N * C, H, W, NTHREADS)
        ctx.shape, ctx.bilinear = x.shape, bilinear
        return y

    @staticmethod
    def backward(ctx, dy):
        N, C, H, W = ctx.shape; dy = dy.contiguous(); dx = torch.empty(ctx.shape); lib = _load()
        (lib.h618_up_bilinear2_bwd if ctx.bilinear else lib.h618_up_nearest2_bwd)(_p(dy), _p(dx), N * C, H, W, NTHREADS)
        return dx, None


def upsample_nearest2(x):
    return _Up.apply(x, False) if _ok(x) and x.dim() == 4 else F.interpolate(x, scale_factor=2)


def upsample_bilinear2(x):
    """F.interpolate(x, scale_factor=2, mode='bilinear') (align_corners=False)."""
    return _Up.apply(x, True) if _ok(x) and x.dim() == 4 else F.interpolate(x, scale_factor=2, mode="bilinear")


# ---------------------------------------------------------------------------------------------- uint8 images
def normalize_u8(img, mean, std, nhwc=False, scale255=True):
    """(img/255 - mean)/std for a uint8 batch in one pass (NCHW, or NHWC -> NCHW with nhwc=True). Returns float32 NCHW."""
    if not available() or img.dtype != torch.uint8:
        x = img.permute(0, 3, 1, 2) if nhwc else img
        x = x.float() / (255.0 if scale255 else 1.0)
        m = torch.as_tensor(mean, dtype=torch.float32).view(1, -1, 1, 1); s = torch.as_tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
        return (x - m) / s
    if img.dim() == 3:
        img = img.unsqueeze(0)
    img = img.contiguous()
    if nhwc:
        N, H, W, C = img.shape
    else:
        N, C, H, W = img.shape
    m = torch.as_tensor(mean, dtype=torch.float32).expand(C).contiguous(); s = torch.as_tensor(std, dtype=torch.float32).expand(C).contiguous()
    scale = (1.0 / ((255.0 if scale255 else 1.0) * s)).contiguous(); bias = (-m / s).contiguous()
    out = torch.empty(N, C, H, W)
    _load().h618_u8_normalize(ctypes.c_void_p(img.data_ptr()), _p(out), N, C, H * W, int(nhwc), _p(scale), _p(bias), NTHREADS)
    return out


# ---------------------------------------------------------------------------------------------- BatchNorm1d on [N, C]
class _BN1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, eps, stash):
        x = x.contiguous(); N, C = x.shape; y = torch.empty_like(x); mean = torch.empty(C); inv = torch.empty(C)
        g = gamma.contiguous() if gamma is not None else None; b = beta.contiguous() if beta is not None else None
        _load().h618_bn1d_fwd(_p(x), _p(g), _p(b), ctypes.c_float(eps), _p(y), _p(mean), _p(inv), N, C, NTHREADS)
        ctx.save_for_backward(x, g, mean, inv); ctx.has = (gamma is not None, beta is not None); stash.append((mean, inv))
        return y

    @staticmethod
    def backward(ctx, dy):
        x, g, mean, inv = ctx.saved_tensors; N, C = x.shape; dy = dy.contiguous(); dx = torch.empty_like(x)
        dg = torch.empty(C) if ctx.has[0] else None; db = torch.empty(C) if ctx.has[1] else None
        _load().h618_bn1d_bwd(_p(dy), _p(x), _p(g), _p(mean), _p(inv), _p(dx), _p(dg), _p(db), N, C, NTHREADS)
        return dx, dg, db, None, None


def _bn1d_forward(self, x):
    if not (self.training and _ok(x) and x.dim() == 2 and x.shape[0] > 1 and (self.weight is None) == (self.bias is None)):
        return self._h618_elem_orig(x)
    stash = []
    y = _BN1d.apply(x, self.weight, self.bias, self.eps, stash)
    if self.running_mean is not None and self.track_running_stats:
        with torch.no_grad():
            mean, inv = stash[0]; M = x.shape[0]
            var = (1.0 / (inv * inv) - self.eps) * (M / (M - 1))
            mom = self.momentum if self.momentum is not None else 1.0 / float(self.num_batches_tracked + 1)
            self.num_batches_tracked += 1
            self.running_mean.mul_(1 - mom).add_(mean, alpha=mom); self.running_var.mul_(1 - mom).add_(var, alpha=mom)
    return y


# ---------------------------------------------------------------------------------------------- variance
class _Var(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, unbiased):
        x = x.contiguous(); D = x.shape[-1]; R = x.numel() // D; v = torch.empty(R); m = torch.empty(R)
        _load().h618_var_last(_p(x), _p(v), _p(m), R, D, int(unbiased), NTHREADS)
        ctx.save_for_backward(x, m); ctx.unbiased = unbiased
        return v.view(x.shape[:-1])

    @staticmethod
    def backward(ctx, dv):
        x, m = ctx.saved_tensors; D = x.shape[-1]
        c = 2.0 / (D - 1 if ctx.unbiased else D)
        return (x - m.view(*x.shape[:-1], 1)) * (dv.unsqueeze(-1) * c), None


def var(x, dim=-1, unbiased=True):
    """x.var(-1) (last dimension only)."""
    if _ok(x) and x.dim() >= 1 and dim in (-1, x.dim() - 1) and x.shape[-1] > (1 if unbiased else 0):
        return _Var.apply(x, unbiased)
    return x.var(dim, unbiased=unbiased)


# ---------------------------------------------------------------------------------------------- embedding
class _Emb(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, w):
        ids = ids.contiguous(); w = w.contiguous(); V, D = w.shape; out = torch.empty(*ids.shape, D)
        rc = _load().h618_embedding_fwd(_p(w), _p(ids), _p(out), _ll(ids.numel()), D, _ll(V), NTHREADS)
        if rc != 0:
            raise IndexError("index out of range in self")
        ctx.save_for_backward(ids); ctx.shape = w.shape
        return out

    @staticmethod
    def backward(ctx, dy):
        (ids,) = ctx.saved_tensors; V, D = ctx.shape; dy = dy.contiguous(); dw = torch.empty(V, D)
        _load().h618_embedding_bwd(_p(dy), _p(ids), _p(dw), _ll(ids.numel()), D, _ll(V), NTHREADS)
        return None, dw


def embedding(ids, weight):
    """F.embedding(ids, weight) for a plain dense weight (no padding_idx, max_norm or sparse gradients)."""
    if _ok(weight) and weight.dim() == 2 and ids.dtype == torch.int64 and ids.numel() > 0 and ids.device.type == "cpu":
        return _Emb.apply(ids, weight)
    return F.embedding(ids, weight)


# ---------------------------------------------------------------------------------------------- ConvTranspose2d, kernel 2, stride 2 (U-Net up-convolution)
def conv_transpose2x2(x, w, b=None):
    """F.conv_transpose2d(x, w, b, stride=2) for a 2x2 kernel: one matrix product and a pixel shuffle."""
    N, Ci, H, W = x.shape; Co = w.shape[1]
    t = x.permute(0, 2, 3, 1).reshape(N * H * W, Ci) @ w.reshape(Ci, Co * 4)
    y = t.view(N, H, W, Co, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(N, Co, 2 * H, 2 * W)
    return y + b.view(1, -1, 1, 1) if b is not None else y


# ---------------------------------------------------------------------------------------------- optimizers and gradient clipping
class AdamW(torch.optim.Optimizer):
    """torch.optim.AdamW (amsgrad off) with one NEON pass over each parameter."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lib = _load()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0; st["exp_avg"] = torch.zeros_like(p); st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1; t = st["step"]
                g = p.grad
                if not (available() and p.dtype == torch.float32 and p.is_contiguous() and g.is_contiguous() and not g.is_sparse and p.device.type == "cpu"):
                    raise RuntimeError("elem.AdamW needs contiguous float32 CPU parameters and dense gradients")
                lib.h618_adamw_step(_p(p), _p(g), _p(st["exp_avg"]), _p(st["exp_avg_sq"]), _ll(p.numel()), ctypes.c_float(group["lr"]), ctypes.c_float(b1),
                                    ctypes.c_float(b2), ctypes.c_float(group["eps"]), ctypes.c_float(group["weight_decay"]),
                                    ctypes.c_float(1.0 - b1 ** t), ctypes.c_float(1.0 - b2 ** t), NTHREADS)
        return loss


class SGD(torch.optim.Optimizer):
    """torch.optim.SGD (momentum, weight decay, nesterov; no dampening) with one NEON pass over each parameter."""

    def __init__(self, params, lr=1e-2, momentum=0.0, weight_decay=0.0, nesterov=False):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lib = _load()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]; first = "momentum_buffer" not in st
                if first:
                    st["momentum_buffer"] = torch.zeros_like(p)
                g = p.grad
                if not (available() and p.dtype == torch.float32 and p.is_contiguous() and g.is_contiguous() and not g.is_sparse and p.device.type == "cpu"):
                    raise RuntimeError("elem.SGD needs contiguous float32 CPU parameters and dense gradients")
                lib.h618_sgd_step(_p(p), _p(g), _p(st["momentum_buffer"]), _ll(p.numel()), ctypes.c_float(group["lr"]), ctypes.c_float(group["momentum"]),
                                  ctypes.c_float(group["weight_decay"]), int(group["nesterov"]), int(first), NTHREADS)
        return loss


def clip_grad_norm_(parameters, max_norm, norm_type=2.0):
    """torch.nn.utils.clip_grad_norm_ for the 2-norm: returns the total norm before clipping."""
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    if norm_type != 2.0 or not available() or not all(g.dtype == torch.float32 and g.is_contiguous() and g.device.type == "cpu" for g in grads):
        return nn.utils.clip_grad_norm_([g for g in grads], max_norm, norm_type) if False else _torch_clip(parameters, max_norm, norm_type)
    lib = _load(); tot = 0.0; out = ctypes.c_double(0.0)
    for g in grads:
        lib.h618_sumsq(_p(g), _ll(g.numel()), ctypes.byref(out), NTHREADS); tot += out.value
    norm = tot ** 0.5
    coef = float(max_norm) / (norm + 1e-6)
    if coef < 1.0:
        for g in grads:
            lib.h618_scale(_p(g), _ll(g.numel()), ctypes.c_float(coef), NTHREADS)
    return torch.tensor(norm, dtype=torch.float32)


def _torch_clip(parameters, max_norm, norm_type):
    return nn.utils.clip_grad_norm_(parameters, max_norm, norm_type)


# ---------------------------------------------------------------------------------------------- module patching
def _simple(name, fn):
    return lambda self, x: fn(x) if _ok(x) else self._h618_elem_orig(x)


def _f_leaky(self, x): return leaky_relu(x, self.negative_slope)
def _f_elu(self, x): return elu(x, self.alpha)
def _f_softmax(self, x): return softmax(x, self.dim if self.dim is not None else -1)
def _f_logsoftmax(self, x): return log_softmax(x, self.dim if self.dim is not None else -1)
def _f_dropout(self, x): return dropout(x, self.p, self.training)
def _f_avg(self, x): return avg_pool2(x)
def _f_max(self, x): return max_pool(x, self.kernel_size, self.stride, self.padding)
def _f_up(self, x): return upsample_nearest2(x) if self.mode == "nearest" else upsample_bilinear2(x)
def _f_emb(self, ids): return embedding(ids, self.weight)
def _f_convt(self, x): return conv_transpose2x2(x, self.weight, self.bias)
def _f_mse(self, x, t): return mse_loss(x, t)
def _f_l1(self, x, t): return l1_loss(x, t)
def _f_bce(self, x, t): return bce_with_logits(x, t)
def _f_sl1(self, x, t): return smooth_l1_loss(x, t)


def _plan(m):
    """(op name, replacement forward) for a module the kernels can take over, else None."""
    t = type(m)
    if t is nn.Sigmoid: return "sigmoid", _simple("sigmoid", sigmoid)
    if t is nn.Tanh: return "tanh", _simple("tanh", tanh)
    if t is nn.LeakyReLU and not m.inplace: return "leaky_relu", _f_leaky
    if t is nn.ELU and not m.inplace: return "elu", _f_elu
    if t is nn.Hardswish and not m.inplace: return "hardswish", _simple("hardswish", hardswish)
    if t is nn.Mish and not m.inplace: return "mish", _simple("mish", mish)
    if t is nn.Softplus and m.beta == 1 and m.threshold == 20: return "softplus", _simple("softplus", softplus)
    if t is nn.Softmax: return "softmax", _f_softmax
    if t is nn.LogSoftmax: return "log_softmax", _f_logsoftmax
    if t is nn.Dropout and not m.inplace: return "dropout", _f_dropout
    if t is nn.BatchNorm1d: return "batch_norm1d", _bn1d_forward
    if t is nn.AvgPool2d and m.kernel_size in (2, (2, 2)) and m.stride in (2, (2, 2), None) and m.padding in (0, (0, 0)) and not m.ceil_mode and m.divisor_override is None:
        return "avg_pool2", _f_avg
    if t is nn.MaxPool2d and not hasattr(m, "_h618_mp_orig") and not m.return_indices and not m.ceil_mode and m.dilation in (1, (1, 1)):
        k = m.kernel_size if isinstance(m.kernel_size, int) else (m.kernel_size[0] if m.kernel_size[0] == m.kernel_size[1] else None)
        if k is not None and not (k == 2 and (m.stride in (None, 2, (2, 2))) and m.padding in (0, (0, 0))):
            return "max_pool", _f_max
    if t is nn.Upsample and m.scale_factor in (2, 2.0, (2.0, 2.0), (2, 2)) and m.size is None and (m.mode == "nearest" or (m.mode == "bilinear" and not m.align_corners)):
        return ("upsample_nearest2" if m.mode == "nearest" else "upsample_bilinear2"), _f_up
    if t is nn.Embedding and m.padding_idx is None and m.max_norm is None and not m.scale_grad_by_freq and not m.sparse:
        return "embedding", _f_emb
    if t is nn.ConvTranspose2d and m.kernel_size == (2, 2) and m.stride == (2, 2) and m.padding == (0, 0) and m.output_padding == (0, 0) and m.groups == 1 and m.dilation == (1, 1):
        return "conv_transpose2x2", _f_convt
    if t is nn.MSELoss and m.reduction == "mean": return "mse_loss", _f_mse
    if t is nn.L1Loss and m.reduction == "mean": return "l1_loss", _f_l1
    if t is nn.BCEWithLogitsLoss and m.reduction == "mean" and m.weight is None and m.pos_weight is None: return "bce_with_logits", _f_bce
    if t is nn.SmoothL1Loss and m.reduction == "mean" and m.beta == 1.0: return "smooth_l1_loss", _f_sl1
    return None


def patch(model):
    """Swap in the kernels for every supported module whose op is enabled in USE. Returns the number patched.
    Replacements are bound methods, so copy.deepcopy(model) copies them correctly; unpatch() restores the originals."""
    if not available():
        return 0
    n = 0
    for m in model.modules():
        if hasattr(m, "_h618_elem_orig"):
            continue
        plan = _plan(m)
        if plan is None or not USE.get(plan[0], False):
            continue
        m._h618_elem_orig = m.forward
        m.forward = types.MethodType(plan[1], m)
        n += 1
    return n


def unpatch(model):
    for m in model.modules():
        if hasattr(m, "_h618_elem_orig"):
            m.__dict__.pop("forward", None)
            del m._h618_elem_orig
