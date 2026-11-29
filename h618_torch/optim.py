"""fuse_optimizer(): PyTorch's fused CPU optimizer step, used only when it gives the right answer.

    from h618_torch import fuse_optimizer

    opt = fuse_optimizer(torch.optim.AdamW(model.parameters(), lr=3e-4))
    ...
    opt.step()                       # as before; schedulers and checkpoints work as before

On the H618, fused=True made the optimizer step 1.4x to 4.5x faster (results/more-optim.txt).
You should not just pass fused=True, though. PyTorch's fused CPU kernels for SGD, Adam, AdamW
and Adagrad walk the parameter, the gradient and the optimizer state in raw memory order and
ignore strides (https://github.com/pytorch/pytorch/issues/205497, open when this was written).
With torch 2.15.0 on this board that meant silently wrong weights when the layouts differ, and
writes outside the tensor for a parameter that is a gappy slice (results/fused-layout.txt).
Resuming a checkpoint saved from a channels_last model into a contiguous one is enough.

So before every step this looks at every tensor the kernel will touch. A parameter group is
fused only if each parameter is densely packed and its gradient and state have the very same
strides. Otherwise that group takes PyTorch's ordinary path for that step. The flags are put
back right after the step, so state_dict() never carries fused=True to another program.

An optimizer that you created with fused=True yourself is protected the same way.
"""
import weakref

import torch

__all__ = ["fuse_optimizer", "unfuse_optimizer", "fused_stats"]

_SUPPORTED = (torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW, torch.optim.Adagrad)
_DTYPES = (torch.float32, torch.float64)
# optimizer -> its hook handles and counters; kept outside the optimizer so that copying or
# pickling an optimizer copies nothing of ours
_installed = weakref.WeakKeyDictionary()


def _dense_strides(t):
    """The strides that matter (dimensions longer than 1) if `t` fills one solid block of
    memory with no gaps and no overlap, in any dimension order. Otherwise None."""
    if t.numel() == 0:
        return ()
    relevant = [(stride, size) for stride, size in zip(t.stride(), t.shape) if size != 1]
    expected = 1
    for stride, size in sorted(relevant):
        if stride != expected:
            return None
        expected *= size
    return tuple(stride for stride, _ in relevant)


def _why_not(optimizer, group):
    """None if the fused kernel is safe for this group right now, else the reason."""
    if group.get("differentiable") or group.get("capturable"):
        return "differentiable or capturable optimizer"
    if isinstance(group.get("lr"), torch.Tensor):
        return "tensor learning rate"
    for p in group["params"]:
        grad = p.grad
        if grad is None:
            continue
        if p.device.type != "cpu" or p.layout is not torch.strided or p.dtype not in _DTYPES:
            return "parameter is not a float32/float64 CPU tensor"
        if grad.layout is not torch.strided or grad.dtype != p.dtype or grad.shape != p.shape:
            return "gradient is sparse or does not match the parameter"
        strides = _dense_strides(p)
        if strides is None:
            return "parameter is not densely packed"
        if _dense_strides(grad) != strides:
            return "gradient layout differs from the parameter"
        for name, value in optimizer.state.get(p, {}).items():
            if name == "step" or not isinstance(value, torch.Tensor):
                continue
            if value.shape != p.shape or value.dtype != p.dtype or _dense_strides(value) != strides:
                return f"optimizer state '{name}' has a different layout from the parameter"
    return None


def _restore(record):
    for group, saved in record.pop("saved", []):
        for key, (present, value) in saved.items():
            if present:
                group[key] = value
            else:
                group.pop(key, None)


def _before_step(optimizer, args, kwargs):
    record = _installed[optimizer]
    _restore(record)                                       # a previous step that raised
    # a closure computes new gradients inside step(), after this check could have seen them
    # (PyTorch passes the optimizer itself as args[0], so the mere presence of args means nothing)
    closure = kwargs.get("closure") is not None or any(callable(a) for a in args)
    saved = record["saved"] = []
    for group in optimizer.param_groups:
        reason = "step(closure) computes gradients after the check" if closure else _why_not(optimizer, group)
        if reason is not None and not group.get("fused"):
            record["unfused"] += 1
            record["last_reason"] = reason
            continue
        saved.append((group, {key: (key in group, group.get(key)) for key in ("fused", "foreach")}))
        group["fused"] = reason is None
        group["foreach"] = False
        if reason is None:
            record["fused"] += 1
        else:                                              # the caller asked for fused=True
            record["unfused"] += 1
            record["last_reason"] = reason


def _after_step(optimizer, args, kwargs):
    _restore(_installed[optimizer])


def fuse_optimizer(optimizer):
    """Make `optimizer` use the fused CPU kernel whenever that is safe. Returns it.

    Works on an existing SGD, Adam, AdamW or Adagrad, before or after it has taken steps.
    Results match the ordinary implementation to rounding (SGD and Adagrad matched exactly or
    nearly so here). A copied or unpickled optimizer is a plain one again: call this on it too.
    """
    if type(optimizer) not in _SUPPORTED:
        raise TypeError(f"{type(optimizer).__name__} has no supported fused CPU kernel; "
                        "use SGD, Adam, AdamW or Adagrad")
    if optimizer not in _installed:
        _installed[optimizer] = {
            "handles": [optimizer.register_step_pre_hook(_before_step),
                        optimizer.register_step_post_hook(_after_step)],
            "fused": 0, "unfused": 0, "last_reason": None}
    return optimizer


def unfuse_optimizer(optimizer):
    """Remove what fuse_optimizer() added. Returns the optimizer."""
    record = _installed.pop(optimizer, None)
    if record is not None:
        _restore(record)
        for handle in record["handles"]:
            handle.remove()
    return optimizer


def fused_stats(optimizer):
    """How many group-steps ran fused or not so far, and why the last one did not."""
    record = _installed.get(optimizer)
    if record is None:
        raise ValueError("fuse_optimizer() was not called on this optimizer")
    return {key: record[key] for key in ("fused", "unfused", "last_reason")}
