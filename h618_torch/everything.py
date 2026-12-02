"""One call for every H618 optimization that works by replacing a module's forward:

    import h618_torch
    h618_torch.everything.patch(model)          # NEON kernels + autotuned conv/linear + a measured oneDNN setting
    opt = h618_torch.elem.AdamW(model.parameters(), lr=1e-3)

Order matters and is handled here: BN+ReLU / pooling / GELU kernels, the elementwise batches, then the autotuned
Conv/ConvTranspose/Linear dispatch. A model also contains work no module patch can reach (nn.LSTM/GRU, the fused
nn.TransformerEncoder fast path, functional attention...), and for that oneDNN is often 2-3x slower than PyTorch's
native kernels on this chip, so on the first call `patch` times the whole model both ways and keeps the faster setting
(`torch.backends.mkldnn.enabled`, a process-wide switch). The first forward pass of a new model therefore takes a
little longer. `unpatch(model)` restores everything, including the switch."""
import time
import types

import torch

from . import autolayer, elem, elem2, elem3, nnops, trainops

_SAVED = {}


def _time_model(fn, args, train, on):
    prev = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = on
    try:
        def once():
            if train:
                out = fn(*args)
                (out.float().sum() if isinstance(out, torch.Tensor) else sum(o.float().sum() for o in out)).backward()
            else:
                with torch.no_grad():
                    fn(*args)
        once()
        best = float("inf")
        for _ in range(3):
            t = time.perf_counter(); once(); best = min(best, time.perf_counter() - t)
        return best
    finally:
        torch.backends.mkldnn.enabled = prev


def _best(fn, args, train):
    t_on, t_off = _time_model(fn, args, train, True), _time_model(fn, args, train, False)
    return (t_off, False) if t_off < t_on * 0.95 else (t_on, True)


def _tune(model, orig_forward, args):
    """Whole-model guard. Times the patched model and the plain model, each with its better oneDNN setting, and keeps
    the winner, so patching can never make a model slower than plain PyTorch with its best setting (small models,
    where the wrapper overhead is larger than the saved time, end up unpatched). Buffers (BatchNorm running
    statistics), gradients and random-number state are restored, so tuning leaves no trace. Returns
    (keep_patches, mkldnn_enabled)."""
    train = model.training and torch.is_grad_enabled()
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    grads = [(p, None if p.grad is None else p.grad.detach().clone()) for p in model.parameters()]
    rng = torch.get_rng_state()
    try:
        t_patched, on_patched = _best(orig_forward, args, train)
        _strip(model)
        t_plain, on_plain = _best(orig_forward, args, train)
    finally:
        with torch.no_grad():
            for b, v in buffers:
                b.copy_(v)
        for p, g in grads:
            p.grad = g
        torch.set_rng_state(rng)
    if t_plain < t_patched * 0.97:
        return False, on_plain
    _apply(model, model._h618_every_autotune)
    return True, on_patched


def _first_call_forward(self, *args, **kw):
    orig = self._h618_every_orig
    self.__dict__.pop("forward", None)
    if kw or not all(isinstance(a, torch.Tensor) for a in args):
        return orig(*args, **kw)
    keep, on = _tune(self, orig, args)
    if not on:
        _SAVED.setdefault(id(self), torch.backends.mkldnn.enabled); torch.backends.mkldnn.enabled = False
    return orig(*args)


def _apply(model, autotune):
    n = nnops.patch(model) + trainops.patch(model) + elem.patch(model) + elem2.patch(model) + elem3.patch(model)
    if autotune:
        n += autolayer.patch(model)
    return n


def _strip(model):
    autolayer.unpatch(model); elem3.unpatch(model); elem2.unpatch(model); elem.unpatch(model); trainops.unpatch(model); nnops.unpatch(model)


def patch(model, autotune=True, tune_global=True):
    n = _apply(model, autotune)
    if tune_global and not hasattr(model, "_h618_every_orig"):
        model._h618_every_autotune = autotune
        model._h618_every_orig = model.forward
        model.forward = types.MethodType(_first_call_forward, model)
    return n


def unpatch(model):
    if hasattr(model, "_h618_every_orig"):
        model.__dict__.pop("forward", None); del model._h618_every_orig
    if id(model) in _SAVED:
        torch.backends.mkldnn.enabled = _SAVED.pop(id(model))
    _strip(model)
