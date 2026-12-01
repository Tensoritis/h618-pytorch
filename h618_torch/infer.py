"""Inference for CNNs: fold BatchNorm into the preceding convolution and run Conv(+BN)(+ReLU) as one NEON kernel call.

    fast = h618_torch.infer.fuse_inference(model.eval())    # returns a new model; the original is untouched
    with torch.no_grad():
        y = fast(x)

Works on Conv2d -> BatchNorm2d [-> ReLU] runs inside nn.Sequential (any nesting). Convolutions the kernels
do not take (1x1, deep layers, dilation, odd groups) keep torch, with the folded weights and a torch ReLU.
Results match the original to float rounding (about 1e-6). Training mode and gradients are not supported:
the folded model is for inference only.
"""
import copy
import ctypes
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import conv as _conv


class FusedConv(nn.Module):
    """Conv2d with BatchNorm folded in, and an optional ReLU, for inference."""

    def __init__(self, conv, bn=None, relu=False):
        super().__init__()
        w = conv.weight.detach().clone()
        b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(w.shape[0])
        if bn is not None:
            scale = (bn.weight.detach() if bn.weight is not None else torch.ones_like(bn.running_mean)) \
                * torch.rsqrt(bn.running_var + bn.eps)
            shift = bn.bias.detach() if bn.bias is not None else torch.zeros_like(bn.running_mean)
            w = w * scale.view(-1, 1, 1, 1)
            b = (b - bn.running_mean) * scale + shift
        self.weight = nn.Parameter(w.contiguous(), requires_grad=False)
        self.bias = nn.Parameter(b.contiguous(), requires_grad=False)
        self.stride, self.padding, self.dilation, self.groups = conv.stride, conv.padding, conv.dilation, conv.groups
        self.relu = relu
        self._kind = None

    def forward(self, x):
        kind = _conv.eligible(x, self.weight, self.stride, self.padding, self.dilation, self.groups)
        if kind is None or torch.is_grad_enabled() and x.requires_grad:
            y = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
            return F.relu(y) if self.relu else y
        return conv_bias_relu(x, self.weight, self.bias, self.stride, self.padding, kind, self.relu)

    def extra_repr(self):
        return f"{self.weight.shape[1] * self.groups}->{self.weight.shape[0]}, k={tuple(self.weight.shape[2:])}, s={self.stride}, relu={self.relu}"


def conv_bias_relu(x, w, b, stride, padding, kind, relu):
    """Forward only: one kernel call, ReLU inside the kernel."""
    lib = _conv._load()
    x = x.contiguous()
    N, Cin, H, W = x.shape
    Cout, _, KH, KW = w.shape
    sh, sw = stride
    ph, pw = padding
    OH = (H + 2 * ph - KH) // sh + 1
    OW = (W + 2 * pw - KW) // sw + 1
    out = torch.empty(N, Cout, OH, OW)
    p = _conv._ptr
    if kind == "dense":
        rc = lib.h618conv_forward(p(x), p(w), p(b), p(out), N, Cin, H, W, Cout, KH, KW, sh, sw, ph, pw, 1, 1, int(relu), _conv.NTHREADS)
    else:
        rc = lib.h618dw_forward(p(x), p(w), p(b), p(out), N, Cin, H, W, KH, KW, sh, sw, ph, pw, int(relu), _conv.NTHREADS)
    if rc != 0:
        y = F.conv2d(x, w, b, stride, padding, 1, 1 if kind == "dense" else Cin)
        return F.relu(y) if relu else y
    return out


def _fuse_sequential(seq):
    names = list(seq._modules.keys())
    mods = [seq._modules[n] for n in names]
    new = {}
    i = n = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Conv2d) and m.padding_mode == "zeros" and not isinstance(m.padding, str):
            j = i + 1
            bn = mods[j] if j < len(mods) and isinstance(mods[j], nn.BatchNorm2d) and not mods[j].training \
                and mods[j].running_mean is not None and mods[j].num_features == m.out_channels else None
            if bn is not None:
                j += 1
            relu = j < len(mods) and isinstance(mods[j], nn.ReLU)
            if relu:
                j += 1
            if bn is not None or relu:
                new[names[i]] = FusedConv(m, bn, relu)
                for k in range(i + 1, j):
                    new[names[k]] = nn.Identity()
                i = j
                n += 1
                continue
        new[names[i]] = m
        i += 1
    for name, mod in new.items():
        seq._modules[name] = mod
    return n


class FusedModel(nn.Module):
    """A fused model plus the oneDNN setting it runs best with (applied around each call)."""

    def __init__(self, model, fused_layers, onednn=None):
        super().__init__()
        self.model, self.fused_layers, self.onednn = model, fused_layers, onednn

    def forward(self, *args, **kwargs):
        if self.onednn is None:
            return self.model(*args, **kwargs)
        with torch.backends.mkldnn.flags(enabled=self.onednn):
            return self.model(*args, **kwargs)


def fuse_inference(model, example=None, seconds=0.3):
    """A fused copy of an eval-mode CNN (see the module docstring); the original is not touched.

    example   an input batch. If given, both oneDNN settings are timed on it and the faster one is used
              for the layers that stay on torch (1x1 convolutions, linear layers, ...). Without it the
              process-wide setting is kept.
    Returns a FusedModel; .fused_layers says how many Conv(+BN)(+ReLU) runs were fused.
    """
    import time
    if model.training:
        raise ValueError("fuse_inference needs model.eval(): BatchNorm statistics are folded into the weights")
    fast = copy.deepcopy(model)
    n = 0
    for m in list(fast.modules()):
        if isinstance(m, nn.Sequential):
            n += _fuse_sequential(m)
    choice = None
    if example is not None:
        times = {}
        with torch.no_grad():
            for flag in dict.fromkeys((torch.backends.mkldnn.enabled, True, False)):
                with torch.backends.mkldnn.flags(enabled=flag):
                    fast(example)
                    ts = []
                    t_end = time.perf_counter() + seconds
                    while len(ts) < 3 or time.perf_counter() < t_end:
                        t0 = time.perf_counter()
                        fast(example)
                        ts.append(time.perf_counter() - t0)
                    times[flag] = sorted(ts)[len(ts) // 2]
        choice = min(times, key=times.get)
    return FusedModel(fast, n, choice)
