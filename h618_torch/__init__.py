"""h618_torch: faster PyTorch matrix multiplies on the Allwinner H618.

The H618 is four Cortex-A53 cores (plain Armv8.0: NEON, no dot-product or fp16 arithmetic),
1 MB of shared L2 and a Mali-G31 GPU. We found no NPU on it (docs/HARDWARE.md). h618_torch
moves matmul-shaped work onto a NEON kernel library (csrc/h618_neon.c) with a 12x8
micro-kernel tuned by measurement on this chip.

    fast = h618_torch.optimize(model.eval(), x)   # start here: tries every option, stock
    y = fast(x)                                   # PyTorch ones included, and checks them

    import h618_torch
    with h618_torch.fast_mode():         # route matmuls to the kernels where they win
        y = model(x)

    opt = h618_torch.fuse_optimizer(opt) # training: PyTorch's fused step, only when safe
    model = h618_torch.load_model(Model, "model.pt")   # load without a second copy in RAM
    loader = h618_torch.fast_loader(loader)            # same batches, for in-memory tensors
    pm = h618_torch.ParallelModel(model, x)            # many separate inputs: pm.map(inputs)
    tuned = h618_torch.tune_training(model, loss_fn, batch)   # fastest training settings
    h618_torch.kernels.patch(model)      # NEON conv / BatchNorm+ReLU / max-pool / GELU kernels for training

    h618_torch.convert(model)            # or: swap nn.Linear for FastLinear, once
    h618_torch.compare(model, x, y)      # is it worth it for this model? which precision?
    python -m h618_torch doctor          # check the setup

Precision: "f32" (exact, the default), "f16" and "bf16" (round A and B, accumulate in f32; on
this chip the kernels then work on f32 panels, so these are for experiments, not speed).
Anything the kernels cannot do, or problems where torch measured faster, stays in torch.
"""
__version__ = "0.1.0"

from . import wcache
from . import kernels, elem, elem2, elem3, seq, autolayer, everything
from .auto import Optimized, optimize
from .data import FastTensorLoader, fast_loader, fast_loader_reason
from ._lib import (H618, PRECISIONS, available, build_info, default_ctx, error, library_path)
from .losses import labelled_cross_entropy
from .loading import load_model, save_checkpoint
from .mode import (FastLinear, FastMode, checkpoint, convert, disable, enable, fast_mode)
from .ops import (addmm, axpy, baddbmm, bias_add, bmm, calibrate, gelu, gemm, get_precision,
                  is_enabled, layernorm, linear, matmul, matmul2d, mm_raw, relu, release,
                  rmsnorm, set_enabled, set_precision, set_threads, silu, softmax, stats,
                  threshold)
from .optim import fuse_optimizer, fused_stats, unfuse_optimizer
from .parallel import ParallelModel
from .training import TunedTraining, tune_training
from .tools import compare, profile
from .wcache import prepack, set_dir as set_cache_dir


__all__ = [
    "__version__", "H618", "PRECISIONS", "available", "build_info", "default_ctx", "error",
    "library_path",
    # dispatch control
    "FastLinear", "FastMode", "fast_mode", "enable", "disable", "convert", "checkpoint",
    "set_precision", "get_precision", "set_enabled", "is_enabled", "set_threads",
    # ops
    "gemm", "mm_raw", "matmul", "matmul2d", "linear", "bmm", "addmm", "baddbmm",
    "relu", "silu", "gelu", "softmax", "rmsnorm", "layernorm", "bias_add", "axpy",
    # bookkeeping
    "calibrate", "threshold", "stats", "release", "wcache",
    # packed weights (compiled once, reused in-process and from disk)
    "prepack", "set_cache_dir",
    # tools
    "optimize", "Optimized", "compare", "profile",
    # training and loading
    "fuse_optimizer", "unfuse_optimizer", "fused_stats", "load_model", "save_checkpoint",
    # data and many inputs
    "fast_loader", "fast_loader_reason", "FastTensorLoader", "ParallelModel",
    # training
    "tune_training", "TunedTraining", "labelled_cross_entropy",
]
