"""tune_training(): find the fastest way to run YOUR model's training step.

    from h618_torch import tune_training, fuse_optimizer

    def loss_fn(model, batch):
        x, y = batch
        return torch.nn.functional.cross_entropy(model(x), y)

    tuned = tune_training(model, loss_fn, next(iter(loader)))
    print(tuned.report())

    model = tuned.prepare(model)                      # memory format, in place
    opt = fuse_optimizer(torch.optim.AdamW(model.parameters()))
    with tuned.settings():                            # the oneDNN switch, restored after
        for batch in loader:
            batch = tuned.batch(batch)                # same memory format as the model
            opt.zero_grad()
            loss_fn(model, batch).backward()
            opt.step()

No one setting is right for training on the H618. Turning oneDNN off made a U-Net step about
1.5x faster and a small LSTM step about 1.5x slower, and channels_last helped one convolution
model and nearly halved the speed of another (results/patterns.txt). So this times forward and
backward on a copy of your model with oneDNN on and off and, for 2-D convolution models, in
channels_last layout. An option is kept only if its loss and gradients match default PyTorch.
That comparison is made with dropout modules switched off. In channels_last layout, dropout
picks different (equally random) elements, so a run will not repeat a contiguous run exactly.
The default is kept unless something is at least `min_gain` times faster.

Your model, its buffers and PyTorch's random numbers are left as they were. The optimizer step
is not timed: use fuse_optimizer() for that. The search needs memory for one extra copy of the
model, its gradients, a second copy of the gradients and the step itself. The choice is for the batch shape you give, so
run it again if the batch size or model size changes a lot.
"""
import contextlib
import copy
import gc
import statistics
import time

import torch
from torch import nn

from . import kernels as _kernels
from . import memory
from .parallel import _onednn

__all__ = ["tune_training", "TunedTraining"]


def _map(obj, fn):
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, dict):
        out = copy.copy(obj)
        for key, value in obj.items():
            out[key] = _map(value, fn)
        return out
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):           # namedtuple
        return type(obj)(*(_map(v, fn) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map(v, fn) for v in obj)
    return obj


def _channels_last(batch):
    def convert(t):
        if t.dim() == 4 and t.is_floating_point():
            return t.contiguous(memory_format=torch.channels_last)
        return t
    return _map(batch, convert)


def _measure(model, loss_fn, batch, seed):
    """One forward and backward with fixed random numbers."""
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    loss = loss_fn(model, batch)
    loss.backward()
    return loss


def _gradients(model):
    """(name, gradient) for every parameter that has one, one dense tensor at a time."""
    for name, p in model.named_parameters():
        if p.grad is not None:
            yield name, p.grad.to_dense() if p.grad.is_sparse else p.grad


def _results(model, loss):
    """The loss and a compact (contiguous, same precision) copy of the gradients."""
    grads = {name: g.detach().clone(memory_format=torch.contiguous_format)
             for name, g in _gradients(model)}
    return loss.detach().double().item(), grads


def _compare(model, loss, want):
    """(relative loss difference, relative difference of all gradients taken together).
    Reads the model's gradients one tensor at a time: memory is short on these boards."""
    loss_difference = abs(loss.detach().double().item() - want[0]) / max(abs(want[0]), 1e-12)
    seen, error, scale = set(), 0.0, 0.0
    for name, g in _gradients(model):
        if name not in want[1]:
            return loss_difference, float("inf")
        seen.add(name)
        reference = want[1][name].to(torch.float64)
        error += (g.to(torch.float64) - reference).square().sum().item()
        scale += reference.square().sum().item()
    if seen != want[1].keys():
        return loss_difference, float("inf")
    return loss_difference, (error / max(scale, 1e-60)) ** 0.5


def _quiet_dropout(model):
    """Switch dropout off for the comparison. In channels_last layout it draws the same random
    numbers in another order: a different mask, equally valid, but not comparable."""
    for module in model.modules():
        if isinstance(module, nn.modules.dropout._DropoutNd) or (
                isinstance(module, (nn.MultiheadAttention, nn.RNNBase)) and module.dropout):
            module.train(False)


class TunedTraining:
    """What tune_training() returns.

    .onednn, .channels_last   the chosen settings
    .kernels                  True if the NEON training kernels (h618_torch.kernels) were chosen
    .speedup                  forward plus backward, against default PyTorch, as measured
    .results                  one row per option
    """

    def __init__(self, row, speedup, results):
        self.onednn, self.channels_last = row["onednn"], row["channels_last"]
        self.kernels = row.get("kernels", False)
        self.name, self.speedup, self.results = row["name"], speedup, results

    def prepare(self, model):
        """Put the model in the chosen memory format and, if chosen, swap in the NEON kernels
        (h618_torch.kernels.patch), in place, and return it."""
        if self.channels_last:
            model.to(memory_format=torch.channels_last)
        if self.kernels:
            _kernels.patch(model)
        return model

    def batch(self, batch):
        """The batch in the matching memory format (4-D float tensors only change)."""
        return _channels_last(batch) if self.channels_last else batch

    @contextlib.contextmanager
    def settings(self):
        """The chosen oneDNN switch, for the whole process, restored on exit."""
        with _onednn(self.onednn):
            yield self

    def report(self):
        lines = [f"{'option':34s} {'ms/step':>9s} {'loss diff':>10s} {'grad diff':>10s}  status"]
        for r in self.results:
            ms = f"{r['ms']:9.2f}" if r["ms"] is not None else f"{'-':>9s}"
            diffs = "".join(f" {d:10.1e}" if d is not None else f" {'-':>10s}"
                            for d in (r["loss_diff"], r["grad_diff"]))
            lines.append(f"{r['name']:34s} {ms}{diffs}  {r['status']}")
        lines.append(f"chosen: {self.name} ({self.speedup:.2f}x default PyTorch, forward + backward)")
        return "\n".join(lines)

    def __repr__(self):
        return f"<TunedTraining {self.name!r}, {self.speedup:.2f}x>"


def tune_training(model, loss_fn, batch, *, tolerance=2e-3, min_gain=1.08, rounds=3,
                  seconds=0.5, channels_last=None, kernels=None, seed=0, reserve_mb=96):
    """Time forward + backward of loss_fn(model, batch) under each option.

    tolerance      largest relative difference in the loss and in the gradients. Default
                   PyTorch's own float32 gradients differed from float64 by up to 4e-4 here.
    min_gain       the default is kept unless an option is this many times faster.
    rounds         the options are timed in turns, so that a warming chip affects all alike.
    seconds        time per option per round (at least one step).
    channels_last  None tries it for models with Conv2d, False never does.
    kernels        None tries the NEON training kernels (h618_torch.kernels) when they are built and
                   the model has a layer they replace, False never does.
    reserve_mb     memory to leave free. An option is skipped, not run, when the search copy
                   would take the board below this (measured on the default option's first
                   run). If even the default does not fit, MemoryError is raised.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("tune_training needs an nn.Module")
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("no parameter requires a gradient: there is nothing to train")
    convolutions = any(isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)) for m in model.modules())
    layouts = (False, True) if convolutions and channels_last is not False else (False,)
    default_switch = torch.backends.mkldnn.enabled
    options = []
    for last in layouts:
        for switch in dict.fromkeys((default_switch, False)):
            name = f"oneDNN {'on' if switch else 'off'}" + (", channels_last" if last else "")
            options.append({"name": name, "onednn": switch, "channels_last": last, "kernels": False, "ms": None,
                            "loss_diff": None, "grad_diff": None, "status": "ok", "times": []})
    replaceable = (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, nn.GELU, nn.SiLU, nn.AdaptiveAvgPool2d)
    if kernels is not False and any(_kernels.available().values()) and any(isinstance(m, replaceable) for m in model.modules()):
        for switch in dict.fromkeys((default_switch, False)):
            options.append({"name": f"oneDNN {'on' if switch else 'off'}, h618 kernels", "onednn": switch,
                            "channels_last": False, "kernels": True, "ms": None,
                            "loss_diff": None, "grad_diff": None, "status": "ok", "times": []})

    reserve = reserve_mb << 20
    free = memory.available()
    # copy of the model + gradients + a second set of gradients + the batch, before activations
    floor = 3 * memory.tensors_bytes(model) + 2 * memory.tensors_bytes(batch)
    if free is not None and free < floor + reserve:
        raise MemoryError(f"tune_training needs about {(floor + reserve) >> 20} MB free for this "
                          f"model, {free >> 20} MB is available: use a smaller batch or model")
    footprint = [None]                    # peak memory of one search step, from the default option

    def fits(option):
        """None if the option may run, else why not."""
        free_now = memory.available()
        if footprint[0] is None or free_now is None:
            return None
        if free_now < footprint[0] + reserve:
            return (f"skipped: needs ~{footprint[0] >> 20} MB, only {free_now >> 20} MB free "
                    f"(reserve {reserve_mb} MB)")
        return None

    def build(option, quiet=False):
        memory.release()                  # the previous copy goes first, and its memory goes back
        replica = copy.deepcopy(model)
        replica.train(model.training)
        if quiet:
            _quiet_dropout(replica)
        if option["channels_last"]:
            replica.to(memory_format=torch.channels_last)
        if option["kernels"]:
            _kernels.patch(replica)
        data = _channels_last(batch) if option["channels_last"] else batch
        return replica, data

    # a loss function may change its batch in place, so each run gets its own copy
    def fresh(data):
        return _map(data, lambda t: t.detach().clone(memory_format=torch.preserve_format)
                    .requires_grad_(t.requires_grad))

    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        reference = None
        for number, option in enumerate(options):          # correctness first
            replica = data = loss = None
            memory.release()
            why = fits(option)
            if why:
                option["status"] = why
                continue
            try:
                start = memory.peak_reset()
                replica, data = build(option, quiet=True)
                with _onednn(option["onednn"]):
                    loss = _measure(replica, loss_fn, fresh(data), seed)
                    if number == 0:
                        footprint[0] = memory.peak_since(start)
                    if number == 0:
                        reference = _results(replica, loss)
                        if not reference[1]:
                            raise ValueError("the loss produced no gradients")
                        replica = data = loss = None
                        replica, data = build(option, quiet=True)
                        loss = _measure(replica, loss_fn, fresh(data), seed)
                        if max(_compare(replica, loss, reference)) > tolerance:
                            raise ValueError("two identical default steps disagree (randomness that "
                                             "torch.manual_seed does not control?): nothing could be "
                                             "checked against them")
                option["loss_diff"], option["grad_diff"] = _compare(replica, loss, reference)
                if not max(option["loss_diff"], option["grad_diff"]) <= tolerance:
                    option["status"] = f"rejected: differs (limit {tolerance:g})"
            except Exception as error:  # noqa: BLE001
                if number == 0:
                    raise
                if isinstance(error, MemoryError) or "not enough memory" in str(error).lower():
                    option["status"] = "skipped: ran out of memory"
                    replica = data = loss = None
                    continue
                option["status"] = f"failed: {type(error).__name__}: {str(error)[:80]}"
        replica = data = loss = reference = None

        for _ in range(rounds):                            # then speed, taking turns
            for option in options:
                if option["status"] != "ok":
                    continue
                replica, data = build(option)
                with _onednn(option["onednn"]):
                    _measure(replica, loss_fn, fresh(data), seed)           # warm up
                    spent, steps = 0.0, 0
                    while steps < 1 or spent < seconds:
                        copy_of_data = fresh(data)
                        t0 = time.perf_counter()
                        _measure(replica, loss_fn, copy_of_data, seed)
                        option["times"].append(time.perf_counter() - t0)
                        spent += option["times"][-1]
                        steps += 1
                replica = data = None

    for option in options:
        times = option.pop("times")
        if times:
            option["ms"] = statistics.median(times) * 1e3
    default = options[0]
    best = min((o for o in options if o["status"] == "ok"), key=lambda o: o["ms"])
    if default["ms"] < min_gain * best["ms"]:
        best = default
    return TunedTraining(best, default["ms"] / best["ms"], options)
