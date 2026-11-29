"""ParallelModel: more inputs per second when they cannot be batched.

    from h618_torch import ParallelModel

    with ParallelModel(model.eval(), [x1, x2]) as pm:      # a few real inputs
        print(pm.report())
        outputs = pm.map(inputs)                           # same order as the inputs
        for y in pm.imap(frames):                          # or as a stream
            ...

PyTorch normally spreads one input over all four cores. For a queue of separate inputs it is
often better to give each core its own input. On the H618 that gave 1.5x to 2.2x more inputs per
second than the best one-at-a-time setting on 6 of 9 test models (results/workflows-speed.txt).
It is not always better: for two small models, threads lost. So nothing is assumed. The constructor times the
ordinary way and four worker threads, each with oneDNN on and off, on your model, and keeps
whatever wins. Batching your inputs, when you can, is often faster still.

Worker threads share one copy of the model, so memory use barely grows. An option is kept only
if its outputs match the ordinary ones. Workers are used only for a model that looks safe to
call from several threads: eval mode, no change to its buffers or attributes in forward, and
not routed through this library's kernels. That check cannot see everything (a global variable,
say), so do not use this with a forward that writes shared state.

Each input gets one core, so one input takes longer even when more finish per second. Calling
the object directly, pm(x), runs one input on all cores. While map() runs, the oneDNN switch is
set for the whole process.
"""
import contextlib
import gc
import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn

from .auto import _difference, _examples, _snapshot

__all__ = ["ParallelModel"]


@contextlib.contextmanager
def _onednn(enabled):
    before = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = enabled
    try:
        yield
    finally:
        torch.backends.mkldnn.enabled = before


def _one(item):
    return _examples(item)[0] if not isinstance(item, list) else ((item,), {})


# attributes that nn.Module manages itself; parameters and buffers are checked separately
_INTERNAL = {"_parameters", "_buffers", "_modules"}


def _state(model):
    """What a forward could leave behind: buffer values and the modules' own attributes."""
    attributes = []
    for name, module in model.named_modules():
        for key, value in vars(module).items():
            if key in _INTERNAL:
                continue
            size = len(value) if isinstance(value, (list, dict, set)) else None
            plain = value if isinstance(value, (int, float, str, bool)) else None
            attributes.append((name, key, id(value), size, plain))
    buffers = {name: b.detach().clone() for name, b in model.named_buffers()}
    return attributes, buffers


def _changed(before, after):
    old, new = {a[:2]: a[2:] for a in before[0]}, {a[:2]: a[2:] for a in after[0]}
    for key in old.keys() | new.keys():
        if old.get(key) != new.get(key):
            return f"attribute '{'.'.join(k for k in key if k)}' changes in forward"
    for name, value in before[1].items():
        other = after[1].get(name)
        if other is None or other.shape != value.shape or not torch.equal(other, value):
            return f"buffer '{name}' changes in forward"
    return None


def _unsafe_modules(model):
    for module in model.modules():
        if type(module).__name__ == "FastLinear":
            return "it uses this library's kernels (FastLinear), which keep shared state"
    return None


class _Workers:
    """Long-lived threads that each run PyTorch on one core."""

    def __init__(self, count):
        main_threads = torch.get_num_threads()
        self.count = count
        self.pool = ThreadPoolExecutor(count, thread_name_prefix="h618-worker")
        ready, done = threading.Barrier(count), threading.Barrier(count)

        def start():
            ready.wait(60)
            torch.set_num_threads(1)
            # PyTorch applies the process-wide count to a thread at its first parallel
            # operation, so run one now, while that count is still 1
            torch.ones(200_000).add_(1).sum()
            torch.ones(64, 64) @ torch.ones(64, 64)
            torch.get_num_threads()
            done.wait(60)

        try:
            for future in [self.pool.submit(start) for _ in range(count)]:
                future.result(120)
        finally:
            torch.set_num_threads(main_threads)

    def run(self, fn, items):
        """fn over items, in order. The first exception is raised after all have stopped."""
        results, errors = [None] * len(items), []
        counter = itertools.count()

        def loop():
            while not errors:
                i = next(counter)
                if i >= len(items):
                    return
                try:
                    results[i] = fn(items[i])
                except BaseException as error:  # noqa: BLE001 - re-raised by the caller
                    errors.append(error)

        for future in [self.pool.submit(loop) for _ in range(min(self.count, len(items)))]:
            future.result()
        if errors:
            raise errors[0]
        return results

    def close(self):
        self.pool.shutdown(wait=True)


class ParallelModel:
    """See the module's description.

    model           an nn.Module in eval mode; it is not copied or modified.
    example_inputs  as for optimize(): a tensor, a tuple of arguments, a dict of keyword
                    arguments, or a list of those. Use real inputs.
    workers         worker threads (default: as many as PyTorch's thread count).
    tolerance       largest relative output difference accepted.
    seconds         how long each of the four options is timed.
    min_gain        workers must beat the ordinary way by this factor to be used.
    onednn          True or False to fix the oneDNN switch, None to try both.

    .parallel       True if map() uses the workers
    .name           the chosen option
    .speedup        inputs per second, against ordinary PyTorch, as measured at start-up
    .reason         why workers are not used, when they were ruled out
    """

    def __init__(self, model, example_inputs, *, workers=None, tolerance=1e-4, seconds=1.5,
                 min_gain=1.1, onednn=None):
        if not isinstance(model, nn.Module):
            raise TypeError("ParallelModel needs an nn.Module")
        if any(m.training for m in model.modules()):
            raise ValueError("call model.eval() first: ParallelModel is for inference")
        self.model = model
        self.workers = workers or torch.get_num_threads()
        self._pool = None
        examples = _examples(example_inputs)

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            before = _state(model)
            references = []
            for args, kwargs in examples:
                first = _snapshot(model(*args, **kwargs))
                if _difference(_snapshot(model(*args, **kwargs)), first) > tolerance:
                    raise ValueError("the model gives different outputs for the same input "
                                     "(randomness or state in forward): nothing could be "
                                     "checked against it")
                references.append(first)
            self.reason = _unsafe_modules(model) or _changed(before, _state(model))
        if self.workers < 2 and self.reason is None:
            self.reason = "only one thread is available"

        switches = (torch.backends.mkldnn.enabled, False) if onednn is None else (onednn,)
        switches = tuple(dict.fromkeys(switches))
        options = [(False, s) for s in switches]
        if self.reason is None:
            self._pool = _Workers(self.workers)
            options += [(True, s) for s in switches]

        # enough work that every worker meets every input several times
        count = max(len(examples), 4 * self.workers)
        probe = [(examples[i % len(examples)], references[i % len(examples)]) for i in range(count)]
        self.results = []
        stock_rate = None
        for parallel, switch in options:
            row = {"name": self._label(parallel, switch), "parallel": parallel, "onednn": switch,
                   "rate": None, "diff": None, "status": "ok"}
            self.results.append(row)
            try:
                with _onednn(switch), torch.random.fork_rng(devices=[]):
                    items = [p[0] for p in probe]
                    outputs = [_snapshot(o) for o in self._run(parallel, items)]
                    row["diff"] = max(_difference(o, p[1]) for o, p in zip(outputs, probe))
                    del outputs
                    done, t0 = 0, time.perf_counter()
                    while done < 2 * len(items) or time.perf_counter() - t0 < seconds:
                        self._run(parallel, items)
                        done += len(items)
                    row["rate"] = done / (time.perf_counter() - t0)
                if not row["diff"] <= tolerance:
                    row["status"] = f"rejected: outputs differ (limit {tolerance:g})"
            except Exception as error:  # noqa: BLE001
                if stock_rate is None:
                    self.close()
                    raise
                row["status"] = f"failed: {type(error).__name__}: {str(error)[:80]}"
            if stock_rate is None:
                stock_rate = row["rate"]
            gc.collect()

        good = [r for r in self.results if r["status"] == "ok"]
        serial = max((r for r in good if not r["parallel"]), key=lambda r: r["rate"],
                     default=self.results[0])
        best = max((r for r in good if r["parallel"]), key=lambda r: r["rate"], default=None)
        chosen = best if best is not None and best["rate"] >= min_gain * serial["rate"] else serial
        self.parallel = chosen["parallel"]
        self.name = chosen["name"]
        self._switch, self._serial_switch = chosen["onednn"], serial["onednn"]
        self.speedup = chosen["rate"] / stock_rate
        if not self.parallel:
            self.close()

    def _label(self, parallel, switch):
        how = f"{self.workers} workers, 1 thread each" if parallel else "one at a time"
        return f"{how}, oneDNN {'on' if switch else 'off'}"

    def _call(self, example):
        args, kwargs = example
        with torch.no_grad():                    # grad mode belongs to each thread
            return self.model(*args, **kwargs)

    def _run(self, parallel, examples):
        if parallel:
            return self._pool.run(self._call, examples)
        return [self._call(e) for e in examples]

    def __call__(self, *args, **kwargs):
        """One input, on all cores."""
        with _onednn(self._serial_switch):
            return self._call((args, kwargs))

    def imap(self, inputs):
        """Outputs for an iterable of inputs, in order, reading ahead a few at a time."""
        if self.parallel and self._pool is None:
            raise RuntimeError("this ParallelModel has been closed")
        iterator = iter(inputs)
        while True:
            chunk = [_one(x) for x in itertools.islice(iterator, 8 * self.workers)]
            if not chunk:
                return
            with _onednn(self._switch):          # restored before the caller sees anything
                outputs = self._run(self.parallel, chunk)
            yield from outputs

    def map(self, inputs):
        """A list of outputs. An input is a tensor, a tuple of arguments, or a dict."""
        return list(self.imap(inputs))

    def report(self):
        lines = [f"{'option':40s} {'inputs/s':>10s} {'diff':>9s}  status"]
        for r in self.results:
            rate = f"{r['rate']:10.2f}" if r["rate"] else f"{'-':>10s}"
            diff = f"{r['diff']:9.1e}" if r["diff"] is not None else f"{'-':>9s}"
            lines.append(f"{r['name']:40s} {rate} {diff}  {r['status']}")
        if self.reason:
            lines.append(f"workers were not tried: {self.reason}")
        lines.append(f"chosen: {self.name} ({self.speedup:.2f}x ordinary PyTorch)")
        return "\n".join(lines)

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return f"<ParallelModel {self.name!r}, {self.speedup:.2f}x>"
