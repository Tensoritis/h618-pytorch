"""Conv1d for the H618. On this chip oneDNN's 1-D convolution is slower than PyTorch's native path for sequences up to 2048
(1.1-2.6x forward, 1.0-1.3x forward+backward; results/kernels-seq.txt). An unfold + matmul version was tried and lost
at K>=5, so it is not used. `conv1d` picks per shape and is differentiable; `patch(model)` swaps it into every nn.Conv1d."""
import types
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_NATIVE_LEN = 2048     # measured: oneDNN-off wins up to L=2048; at L=4000 K=9 it loses (0.83x), so longer sequences stay on torch's default


def _native(x, w, b, stride, padding, dilation, groups):
    prev = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        return F.conv1d(x, w, b, stride, padding, dilation, groups)
    finally:
        torch.backends.mkldnn.enabled = prev


def conv1d(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    """F.conv1d with a per-shape choice of the fastest implementation. Same results to float rounding."""
    if x.dtype != torch.float32 or x.device.type != "cpu" or not isinstance(padding, int):
        return F.conv1d(x, w, b, stride, padding, dilation, groups)
    stride = stride if isinstance(stride, int) else stride[0]; dilation = dilation if isinstance(dilation, int) else dilation[0]
    if groups == 1 and x.shape[2] <= MAX_NATIVE_LEN:
        return _native(x, w, b, stride, padding, dilation, groups)
    return F.conv1d(x, w, b, stride, padding, dilation, groups)


def _fwd(self, x):
    if self.padding_mode != "zeros" or not isinstance(self.padding, tuple):
        return self._h618_seq_orig(x)
    return conv1d(x, self.weight, self.bias, self.stride[0], self.padding[0], self.dilation[0], self.groups)


def patch(model):
    n = 0
    for m in model.modules():
        if type(m) is nn.Conv1d and not hasattr(m, "_h618_seq_orig") and m.padding_mode == "zeros" and isinstance(m.padding, tuple):
            m._h618_seq_orig = m.forward; m.forward = types.MethodType(_fwd, m); n += 1
    return n


def unpatch(model):
    for m in model.modules():
        if hasattr(m, "_h618_seq_orig"):
            m.__dict__.pop("forward", None); del m._h618_seq_orig
