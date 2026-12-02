"""Per-layer autotuned dispatch for convolutions, transposed convolutions and Linear.

On the H618 neither oneDNN nor PyTorch's native kernels win everywhere: with oneDNN switched off, grouped 3x3 convs
ran 3.4x faster, 1x1 convs 2.5x, 5x5 1.6x, strided 3x3 1.4x, convs with Cin*K*K > 1152 2.1x and 2x2 transposed convs
4.5x (results/probe3.txt) -- while depthwise and small-channel convs are faster with oneDNN. A single global switch
cannot capture that, so this module times each layer's real shape once, both ways (and our NEON conv kernels where
they apply), and then always uses the winner. Forward and backward run under the same setting.

    from h618_torch import autolayer
    autolayer.patch(model)          # nn.Conv2d / nn.Conv1d / nn.ConvTranspose2d / nn.Linear
    autolayer.save("tune.json"); autolayer.load("tune.json")     # reuse the timings across runs
"""
import json
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import conv as _conv

_CHOICE = {}            # key -> "onednn" | "native" | "neon" | "pixelshuffle"
REPS = 3


def _flag(on):
    prev = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = on
    return prev


class _Gen(torch.autograd.Function):
    """conv / conv-transpose / linear computed with oneDNN on or off, and the backward under the same setting."""

    @staticmethod
    def forward(ctx, x, w, b, spec, on):
        prev = _flag(on)
        try:
            with torch.no_grad():
                y = _apply(spec, x, w, b)
        finally:
            torch.backends.mkldnn.enabled = prev
        ctx.save_for_backward(x, w); ctx.spec, ctx.on, ctx.has_b = spec, on, b is not None
        return y

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors; spec = ctx.spec
        prev = _flag(ctx.on)
        try:
            with torch.no_grad():
                g = g.contiguous()
                if spec[0] == "linear":
                    gx = g @ w if ctx.needs_input_grad[0] else None
                    gw = g.reshape(-1, g.shape[-1]).t() @ x.reshape(-1, x.shape[-1]) if ctx.needs_input_grad[1] else None
                    gb = g.reshape(-1, g.shape[-1]).sum(0) if ctx.has_b and ctx.needs_input_grad[2] else None
                else:
                    _, stride, padding, dilation, transposed, out_pad, groups = spec
                    mask = [ctx.needs_input_grad[0], ctx.needs_input_grad[1], bool(ctx.has_b and ctx.needs_input_grad[2])]
                    bias_sizes = [w.shape[1] * groups if transposed else w.shape[0]] if ctx.has_b else None
                    gx, gw, gb = torch.ops.aten.convolution_backward(g, x, w, bias_sizes, list(stride), list(padding), list(dilation),
                                                                    transposed, list(out_pad), groups, mask)
        finally:
            torch.backends.mkldnn.enabled = prev
        return gx, gw, gb, None, None


def _apply(spec, x, w, b):
    if spec[0] == "linear":
        return F.linear(x, w, b)
    _, stride, padding, dilation, transposed, out_pad, groups = spec
    nd = x.dim() - 2
    if transposed:
        f = F.conv_transpose2d if nd == 2 else F.conv_transpose1d
        return f(x, w, b, stride, padding, out_pad, groups, dilation)
    f = F.conv2d if nd == 2 else F.conv1d
    return f(x, w, b, stride, padding, dilation, groups)


def _run(choice, spec, x, w, b):
    if choice == "neon":
        _, stride, padding, dilation, _, _, groups = spec
        return _conv.conv2d(x, w, b, stride, padding, dilation, groups)
    return _Gen.apply(x, w, b, spec, choice == "onednn")


def _candidates(spec, x, w):
    c = ["onednn", "native"]
    if spec[0] == "conv" and x.dim() == 4 and not spec[4] and _conv.eligible(x, w, spec[1], spec[2], spec[3], spec[6]):
        c.append("neon")
    return c


def _time(choice, spec, x, w, b, train):
    def once():
        xi = x.detach().clone().requires_grad_(train)
        y = _run(choice, spec, xi, w, b)
        if train:
            y.sum().backward()
    once()
    best = float("inf")
    for _ in range(REPS):
        t = time.perf_counter(); once(); best = min(best, time.perf_counter() - t)
    return best


def _key(spec, x, w, b, train):
    return json.dumps([spec, list(x.shape), list(w.shape), b is not None, train], default=list)


def choose(spec, x, w, b, train):
    k = _key(spec, x, w, b, train)
    if k not in _CHOICE:
        wd = w.detach(); bd = b.detach() if b is not None else None
        wd = wd.clone().requires_grad_(train and w.requires_grad); bd = bd.clone().requires_grad_(train and b.requires_grad) if bd is not None else None
        times = {c: _time(c, spec, x.detach(), wd, bd, train) for c in _candidates(spec, x, w)}
        _CHOICE[k] = min(times, key=times.get)
    return _CHOICE[k]


def _supported(x, w):
    return x.dtype == torch.float32 and w.dtype == torch.float32 and x.device.type == "cpu" and x.numel() > 0


def _go(spec, x, w, b):
    train = torch.is_grad_enabled() and (x.requires_grad or w.requires_grad)
    return _run(choose(spec, x, w, b, train), spec, x, w, b)


def _conv_fwd(self, x):
    nd = len(self.kernel_size)
    if not _supported(x, self.weight) or x.dim() != nd + 2 or self.padding_mode != "zeros" or isinstance(self.padding, str):
        return self._h618_auto_orig(x)
    spec = ("conv", tuple(self.stride), tuple(self.padding), tuple(self.dilation), False, (0,) * nd, self.groups)
    return _go(spec, x, self.weight, self.bias)


def _convt_fwd(self, x, output_size=None):
    nd = len(self.kernel_size)
    if output_size is not None or not _supported(x, self.weight) or x.dim() != nd + 2 or self.padding_mode != "zeros":
        return self._h618_auto_orig(x, output_size)
    spec = ("conv", tuple(self.stride), tuple(self.padding), tuple(self.dilation), True, tuple(self.output_padding), self.groups)
    return _go(spec, x, self.weight, self.bias)


def _linear_fwd(self, x):
    if not _supported(x, self.weight) or x.dim() < 2:
        return self._h618_auto_orig(x)
    return _go(("linear",), x, self.weight, self.bias)


def patch(model, linear=True):
    """Use autotuned dispatch for every Conv1d/Conv2d/ConvTranspose1d/2d (zero padding) and, if linear, nn.Linear.
    Replacements are bound methods (deepcopy-safe). Returns the number of layers patched."""
    n = 0
    for m in model.modules():
        if hasattr(m, "_h618_auto_orig"):
            continue
        t = type(m)
        if t in (nn.Conv1d, nn.Conv2d):
            fn = _conv_fwd
        elif t in (nn.ConvTranspose1d, nn.ConvTranspose2d):
            fn = _convt_fwd
        elif t is nn.Linear and linear:
            fn = _linear_fwd
        else:
            continue
        m._h618_auto_orig = m.forward; m.forward = types.MethodType(fn, m); n += 1
    return n


def unpatch(model):
    for m in model.modules():
        if hasattr(m, "_h618_auto_orig"):
            m.__dict__.pop("forward", None); del m._h618_auto_orig


def save(path):
    with open(path, "w") as f:
        json.dump(_CHOICE, f)


def load(path):
    with open(path) as f:
        _CHOICE.update(json.load(f))


def choices():
    """{shape key: chosen implementation} for everything tuned so far."""
    return dict(_CHOICE)
