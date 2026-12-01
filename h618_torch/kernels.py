"""One call for the hand-written NEON training kernels: convolutions (incl. depthwise), BatchNorm+ReLU,
2x2 max-pool, GELU, SiLU, global average pooling, and (explicitly) fused cross-entropy.

    import h618_torch
    h618_torch.kernels.patch(model)        # swaps in only the layers where the kernel measured faster than torch
    loss = h618_torch.kernels.cross_entropy(model(x), y)
    h618_torch.kernels.unpatch(model)

Build the libraries first (`sh csrc/build.sh`); without them everything stays on torch.
"""
from . import conv, nnops, trainops
from .trainops import cross_entropy


def available():
    """{'conv': bool, 'nnops': bool, 'trainops': bool} - which native libraries were found."""
    return {"conv": conv.available(), "nnops": nnops.available(), "trainops": trainops.available()}


def patch(model):
    """Patch every layer a kernel can take over; returns the number of modules changed."""
    return conv.patch(model) + nnops.patch(model) + trainops.patch(model)


def unpatch(model):
    conv.unpatch(model)
    nnops.unpatch(model)
    trainops.unpatch(model)
