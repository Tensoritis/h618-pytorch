"""load_model(): load a checkpoint without holding the weights in RAM twice.

    from h618_torch import load_model, save_checkpoint

    model = load_model(lambda: MyModel(cfg), "model.pt")              # safe default
    model = load_model(lambda: MyModel(cfg), "model.pt", mmap=True)   # fastest, read below
    ...
    save_checkpoint(model.state_dict(), "model.pt")

The usual `model = MyModel(); model.load_state_dict(torch.load(path))` creates random weights,
reads a second copy of them, then copies one into the other. The PyTorch recipe that avoids
this builds the model on the "meta" device (shapes only) and assigns the loaded tensors. For a
134 MB checkpoint already in the file cache, the H618 was ready in 0.22 to 0.24 s instead of
1.96 to 1.99 s (one run took 2.6 s), with a peak of 398 MB instead of 509 MB. With mmap=True it
was ready in 0.04 to 0.05 s with a peak of 384 MB (results/more-load.txt). A first load from a
cold SD card was not measured.

Used as it is, that recipe has traps, all seen on the board (results/load-traps.txt):
tied weights come apart, non-persistent buffers and tensors stored as plain attributes stay
empty on the meta device, and an fp16 checkpoint turns the model into an fp16 model. Here tied
weights are tied again, dtypes are converted back to the model's, and if anything is left on
the meta device, or construction fails there, the model is loaded the ordinary way instead.
`model.h618_load` says which way it went and why.

Both ways build on the meta device and assign the loaded tensors, so there is one copy of the
weights. With mmap=False (the default) the file is read into memory and has no further hold
on the model. With mmap=True nothing is read until it is used, but the weights stay backed by
the file. Changing them is safe (pages are copied, the file is not touched). Plain
torch.save() over that same file is NOT: on the board the process died with SIGBUS, and the
save truncates the file first, so the checkpoint is at risk too. That is why mapping is
something you ask for. save_checkpoint() writes a new file and renames it into place, which
is safe either way.
"""
import copy
import os
import tempfile
from collections import OrderedDict

import torch
from torch import nn

__all__ = ["load_model", "save_checkpoint"]


def _read(path, key, mmap):
    note = None
    if mmap:
        try:
            data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except (RuntimeError, ValueError) as error:   # files in the pre-1.6 format cannot be mapped
            if "mmap" not in str(error):
                raise
            mmap, note = False, "the file is in the old format that cannot be memory-mapped"
    if not mmap:
        data = torch.load(path, map_location="cpu", weights_only=True)
    return (data[key] if key is not None else data), mmap, note


def _named(model):
    """Every parameter and buffer under every name it has, tied ones repeated."""
    yield from model.named_parameters(remove_duplicate=False)
    yield from model.named_buffers(remove_duplicate=False)


def _slot(model, name):
    path, _, leaf = name.rpartition(".")
    module = model.get_submodule(path)
    table = module._parameters if leaf in module._parameters else module._buffers
    return table, leaf


def _holds_meta(value, depth=0):
    if isinstance(value, torch.Tensor):
        return value.is_meta
    if depth < 3 and isinstance(value, dict):
        return any(_holds_meta(v, depth + 1) for v in value.values())
    if depth < 3 and isinstance(value, (list, tuple, set)):
        return any(_holds_meta(v, depth + 1) for v in value)
    return False


def _left_on_meta(model):
    for name, tensor in _named(model):
        if tensor.is_meta:
            return name
    for path, module in model.named_modules():
        for attr, value in vars(module).items():
            if attr not in ("_parameters", "_buffers", "_modules") and _holds_meta(value):
                return f"{path}.{attr}" if path else attr
    return None


class _CannotAssign(Exception):
    pass


def _private_copy(state):
    """The same tensors in a new state dict. load_state_dict(assign=True) writes that choice
    into the dict's hidden metadata, where it would silently apply to the next load too."""
    fresh = OrderedDict(state)
    metadata = getattr(state, "_metadata", None)
    if metadata is not None:
        fresh._metadata = copy.deepcopy(metadata)
    return fresh


def _assigned_model(build, state, strict):
    with torch.device("meta"):
        model = build()
    if not isinstance(model, nn.Module):
        raise TypeError("build() must return an nn.Module")
    before = list(_named(model))
    dtypes = {name: t.dtype for name, t in before}
    ties = {}
    for name, tensor in before:
        ties.setdefault(id(tensor), []).append(name)
    model.load_state_dict(_private_copy(state), strict=strict, assign=True)

    after = dict(_named(model))
    # give every loaded tensor the dtype the model was built with, as an ordinary load would
    for name, tensor in after.items():
        wanted = dtypes.get(name)
        if wanted is None or tensor.is_meta or tensor.dtype == wanted:
            continue
        table, leaf = _slot(model, name)
        converted = tensor.detach().to(wanted)
        table[leaf] = (nn.Parameter(converted, requires_grad=tensor.requires_grad)
                       if isinstance(tensor, nn.Parameter) else converted)
    after = dict(_named(model))
    for names in ties.values():
        if len(names) < 2:
            continue
        loaded = [n for n in names if n in after and not after[n].is_meta]
        if not loaded:
            continue
        first = after[loaded[0]]
        if any(not torch.equal(first, after[n]) for n in loaded[1:]):
            raise _CannotAssign(f"the checkpoint has different values for the tied weights {names}")
        for name in names:
            table, leaf = _slot(model, name)
            table[leaf] = first
    stuck = _left_on_meta(model)
    if stuck is not None:
        raise _CannotAssign(f"'{stuck}' is not in the checkpoint, so it stayed empty on the meta device")
    return model


def load_model(build, checkpoint, *, key=None, strict=True, mmap=False):
    """Return `build()` with the weights from `checkpoint`.

    build:       a function with no arguments that constructs the model, e.g. a class or lambda.
                 It may be called twice (see below), so it should have no side effects.
    checkpoint:  path of a file written by torch.save() holding a state dict.
    key:         if the file holds a dictionary with the state dict under a key, e.g. "model".
    strict:      as in load_state_dict().
    mmap:        map the file instead of reading it. Faster to start, but then never write
                 over the file except with save_checkpoint() (see the top of this module).

    Falls back to the ordinary way (build the model, copy the weights in) whenever assigning
    them could give a different model, so errors such as missing keys are PyTorch's usual ones.
    model.h618_load is {"assigned": one copy only?, "mapped": file-backed?, "reason": why not}.
    """
    state, mapped, note = _read(checkpoint, key, mmap)
    try:
        model = _assigned_model(build, state, strict)
    except Exception as error:  # noqa: BLE001 - the ordinary load below reports real errors
        reason = f"{type(error).__name__}: {str(error).strip().splitlines()[0][:200]}"
    else:
        model.h618_load = {"assigned": True, "mapped": mapped, "reason": note}
        return model
    model = build()
    model.load_state_dict(state, strict=strict)           # copies, so nothing stays mapped
    model.h618_load = {"assigned": False, "mapped": False, "reason": reason}
    return model


def save_checkpoint(obj, path):
    """torch.save() to a temporary file in the same folder, then rename it over `path`.

    The old file stays intact until the new one is complete, and a model still memory-mapped
    from the old file keeps seeing the old contents.
    """
    path = os.fspath(path)
    handle, temporary = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)),
                                         prefix=os.path.basename(path) + ".", suffix=".tmp")
    os.close(handle)
    try:
        torch.save(obj, temporary)
        with open(temporary, "rb+") as f:
            os.fsync(f.fileno())
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(temporary, 0o666 & ~umask)            # mkstemp makes the file owner-only
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
