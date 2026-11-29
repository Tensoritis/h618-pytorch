"""Run a model on the H618 without editing it: fast_mode(), FastLinear, convert().

    import h618_torch
    with h618_torch.fast_mode():
        y = model(x)                       # every matmul-shaped op goes to the kernels
        loss.backward()

fast_mode() installs a TorchFunctionMode that intercepts torch.matmul / torch.mm /
torch.bmm / addmm / baddbmm / F.linear and the element-wise activations, and hands the ones
that are big enough to ops.py - which runs them on the H618 kernel library and falls back to
torch otherwise. Everything the library cannot do - convolutions, attention, odd shapes and
dtypes - runs as before.

convert(model) swaps nn.Linear for FastLinear instead: no interception, no per-call overhead,
and it survives torch.compile(). Combine it with fast_mode(linear=False) for the rest.
"""
import threading

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from . import ops

_MM = {torch.mm, torch.Tensor.mm, torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__}
_BMM = {torch.bmm, torch.Tensor.bmm}
_ADDMM = {torch.addmm, torch.Tensor.addmm}
_BADDBMM = {torch.baddbmm, torch.Tensor.baddbmm}
# Only the activations where one fused kernel replaces several torch ones. ReLU is not here:
# torch's own is already vectorized and multithreaded, and the kernel needs a copy and runs on
# one thread. erf GELU is not here either: the C version calls scalar erff per element.
_ELTWISE = {F.silu: "silu", F.gelu: "gelu"}

_busy = threading.local()
_stack = threading.local()


def _active():
    return getattr(_stack, "modes", [])


def _current():
    modes = _active()
    return modes[-1] if modes else None


def _big_enough(macs, linear=False):
    """Is this op worth an FFI round trip and the packing? (ops.calibrate decides)"""
    return macs >= ops.threshold(linear=linear)


class FastMode(TorchFunctionMode):
    """Dispatch matmul-shaped ops to the H618 (options: linear, matmul, eltwise, precision)."""

    def __init__(self, linear=True, matmul=True, eltwise=True, precision=None, **_ignored):
        super().__init__()
        self.linear = bool(linear)
        self.matmul = bool(matmul)
        self.eltwise = bool(eltwise)
        self.precision = precision
        self.opts = {"linear": self.linear, "matmul": self.matmul, "eltwise": self.eltwise,
                     "precision": precision}
        self._prev_precision = None

    def __enter__(self):
        if self.precision is not None:
            self._prev_precision = ops.set_precision(self.precision)
        out = super().__enter__()
        if not hasattr(_stack, "modes"):
            _stack.modes = []
        _stack.modes.append(self)
        return out

    def __exit__(self, *exc):
        try:
            modes = _active()
            if self in modes:
                modes.remove(self)
        finally:
            if self._prev_precision is not None:
                ops.set_precision(self._prev_precision)
                self._prev_precision = None
        return super().__exit__(*exc)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(_busy, "depth", 0):          # already inside our own dispatch
            return func(*args, **kwargs)
        try:
            _busy.depth = getattr(_busy, "depth", 0) + 1
            out = self._route(func, args, kwargs) if ops.is_enabled() else None
        finally:
            _busy.depth = getattr(_busy, "depth", 0) - 1
        return out if out is not None else func(*args, **kwargs)

    # -- routing ---------------------------------------------------------------------------
    def _route(self, func, args, kwargs):
        if func is F.linear:
            return self._linear(args, kwargs)
        if func in _MM:
            return self._mm(args, kwargs)
        if func in _BMM:
            return self._bmm(args, kwargs)
        if func in _ADDMM:
            return self._addmm(args, kwargs)
        if func in _BADDBMM:
            return self._baddbmm(args, kwargs)
        if func in _ELTWISE:
            return self._elt(func, args, kwargs)
        return None

    def _linear(self, args, kwargs):
        x, w = args[0], args[1]
        b = args[2] if len(args) > 2 else kwargs.get("bias")
        if not self.linear or not ops._usable(x, w) or x.numel() == 0:
            return None
        # inference: the weight stays packed (an inference tensor cannot be tracked, so no)
        cached = not ops._needs_grad(x, w, b) and not w.is_inference()
        if not _big_enough(x.numel() // max(x.shape[-1], 1) * w.numel(), linear=cached):
            return None
        # ops.linear ignores the cache while gradients are needed; in inference this keeps a
        # layer's packed panels across calls instead of re-packing its weight every time.
        return ops.linear(x, w, b, cache_w=("mode", id(w)))

    def _mm(self, args, kwargs):
        a, b = args[0], args[1]
        if not self.matmul or not ops._usable(a, b) or a.numel() == 0 or b.numel() == 0:
            return None
        if ops._needs_grad(a, b):
            return None                     # training: only torch's matmul records gradients
        if a.dim() < 2 or b.dim() < 2:
            return None
        if not _big_enough(a.numel() * b.shape[-1]):      # M * K * N
            return None
        return ops.matmul(a, b)

    def _bmm(self, args, kwargs):
        a, b = args[0], args[1]
        if not self.matmul or not ops._usable(a, b) or a.dim() != 3 or b.dim() != 3:
            return None
        if ops._needs_grad(a, b):
            return None
        if not _big_enough(a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2]):
            return None
        return ops.bmm(a, b)

    def _addmm(self, args, kwargs):
        if not self.matmul or len(args) < 3:
            return None
        a, b = args[1], args[2]
        if not ops._usable(a, b) or a.dim() != 2 or b.dim() != 2:
            return None
        if ops._needs_grad(args[0], a, b):
            return None
        if not _big_enough(a.shape[0] * b.shape[1] * a.shape[1]):
            return None
        return ops.addmm(args[0], a, b,
                         kwargs.get("beta", args[3] if len(args) > 3 else 1),
                         kwargs.get("alpha", args[4] if len(args) > 4 else 1))

    def _baddbmm(self, args, kwargs):
        if not self.matmul or len(args) < 3:
            return None
        a, b = args[1], args[2]
        if not ops._usable(a, b) or a.dim() != 3 or b.dim() != 3:
            return None
        if ops._needs_grad(args[0], a, b):
            return None
        if not _big_enough(a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2]):
            return None
        return ops.baddbmm(args[0], a, b,
                           kwargs.get("beta", args[3] if len(args) > 3 else 1),
                           kwargs.get("alpha", args[4] if len(args) > 4 else 1))

    def _elt(self, func, args, kwargs):
        x = args[0] if args else kwargs.get("input")
        if not self.eltwise or not ops._usable(x) or x.numel() == 0:
            return None
        if kwargs.get("inplace", False):
            return None                     # torch keeps the in-place kernels
        act = _ELTWISE[func]
        if act == "gelu":
            approx = kwargs.get("approximate", args[1] if len(args) > 1 else "none")
            return ops.gelu(x, approximate=approx) if approx == "tanh" else None
        return ops.silu(x)


def fast_mode(**kw):
    """Context manager that routes matmul-type ops to the H618 (see FastMode)."""
    return FastMode(**kw)


_global_mode = None


def enable(**kw):
    """Route matmul-type ops to the H618 until disable() is called."""
    global _global_mode
    if _global_mode is None:
        _global_mode = FastMode(**kw)
        _global_mode.__enter__()


def disable():
    """Undo enable()."""
    global _global_mode
    if _global_mode is not None:
        mode, _global_mode = _global_mode, None
        mode.__exit__(None, None, None)


def checkpoint(function, *args, use_reentrant=False, **kwargs):
    """torch.utils.checkpoint.checkpoint that re-runs the forward the way it first ran.

    Gradient checkpointing calls `function` again inside backward(); if the H618 dispatch
    were not active then, nothing would match what the forward pass saved. Outside an
    fast_mode() this is plain torch.utils.checkpoint.checkpoint.
    """
    from torch.utils.checkpoint import checkpoint as _ckpt
    cur = _current()
    if cur is None:
        return _ckpt(function, *args, use_reentrant=use_reentrant, **kwargs)
    cfg = dict(cur.opts)

    def run(*a, **k):
        if _current() is not None:
            return function(*a, **k)
        with FastMode(**cfg):
            return function(*a, **k)

    return _ckpt(run, *args, use_reentrant=use_reentrant, **kwargs)


class FastLinear(torch.nn.Linear):
    """nn.Linear whose matmul runs on the H618 cores: no mode, no interception, and it
    works under torch.compile(). `fused_relu` (set by convert()) applies the ReLU in the
    GEMM epilogue.

    In inference (no autograd) the weight's packed panels are kept in the weight cache, so a
    loop over batches packs once instead of once per batch; while training the weight changes
    every step, so the cache is skipped rather than invalidated on every call.
    """

    fused_relu = False

    def forward(self, x):
        act = "relu" if self.fused_relu else None
        if torch.is_grad_enabled() and (x.requires_grad or self.weight.requires_grad):
            return ops.linear(x, self.weight, self.bias, act)
        return ops.linear(x, self.weight, self.bias, act, cache_w=("FastLinear", id(self)))

    def extra_repr(self):
        return super().extra_repr() + (", fused_relu=True" if self.fused_relu else "")


def convert(model, fuse_relu=True):
    """Replace every nn.Linear in `model` (in place, submodules included) with FastLinear.

    With fuse_relu, a ReLU that directly follows a Linear inside a Sequential is applied in
    the GEMM epilogue and the ReLU module is dropped. Returns the model.
    """
    def visit(module):
        for _name, child in module.named_children():
            if type(child) is torch.nn.Linear:
                child.__class__ = FastLinear
            else:
                visit(child)
        if fuse_relu and isinstance(module, torch.nn.Sequential):
            kids = list(module.named_children())
            for (_n1, m1), (n2, m2) in zip(kids, kids[1:]):
                if isinstance(m1, FastLinear) and type(m2) is torch.nn.ReLU:
                    m1.fused_relu = True
                    module._modules[n2] = torch.nn.Identity()

    if type(model) is torch.nn.Linear:
        model.__class__ = FastLinear
    visit(model)
    return model
