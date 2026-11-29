#!/usr/bin/env python3
"""fast_loader() must equal DataLoader; ParallelModel must equal calling the model.

    python tests/test_workflows.py
"""
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import (BatchSampler, DataLoader, Dataset, IterableDataset,  # noqa: E402
                              RandomSampler, Sampler, SequentialSampler, Subset,
                              SubsetRandomSampler, TensorDataset, WeightedRandomSampler,
                              random_split)

from h618_torch import ParallelModel, fast_loader, fast_loader_reason  # noqa: E402

torch.set_num_threads(4)
_fail = _checks = 0


def check(name, ok, detail=""):
    global _fail, _checks
    _checks += 1
    _fail += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))


# ------------------------------------------------------------------------------ loaders --
def record(make, fast, epochs=3, body_uses_rng=True, stop_after=None):
    """Everything observable from iterating: batches, their form, and the random numbers a
    training loop would see between and after them."""
    torch.manual_seed(123)
    loader, extra = make()
    if fast:
        loader = fast_loader(loader)
    seen = []
    for _ in range(epochs):
        iterator = iter(loader)
        seen.append(("after-iter", torch.rand(1).item()))
        for i, batch in enumerate(iterator):
            seen.append((type(batch).__name__, [(tuple(t.shape), str(t.dtype), t.stride(), t.clone()) for t in batch]))
            if body_uses_rng:
                seen.append(("body", torch.rand(1).item()))          # like dropout
            if stop_after is not None and i == stop_after:
                break
    seen.append(("end", torch.rand(1).item()))
    if extra is not None:                                            # a user's own generator
        seen.append(("generator", torch.rand(1, generator=extra).item()))
    return seen, len(loader)


def equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def loaders():
    torch.manual_seed(0)
    x = torch.randn(103, 3, 8, 6)
    x_cl = x.contiguous(memory_format=torch.channels_last)
    x_t = torch.randn(7, 103).t()                                    # not contiguous
    y = torch.randint(0, 10, (103,))
    ds = TensorDataset(x, y)

    class EveryThird(Sampler):                                       # a lazy, adapting sampler
        def __init__(self):
            self.calls = 0

        def __iter__(self):
            self.calls += 1
            for i in range(0, 103, 3):
                yield (i + self.calls + int(torch.randint(0, 5, ()))) % 103

        def __len__(self):
            return 35

    def own(seed=9):
        return torch.Generator().manual_seed(seed)

    def simple(**kw):
        return lambda: (DataLoader(ds, **kw), None)

    def with_generator(**kw):
        def make():
            g = own()
            return DataLoader(ds, generator=g, **kw), g
        return make

    def sampler_with_generator():
        g = own()
        return DataLoader(ds, batch_size=10, sampler=RandomSampler(ds, generator=g)), g

    def split(nested):
        def make():
            a, _ = random_split(ds, [80, 23], generator=own(3))
            if nested:
                a = Subset(a, list(range(5, 70, 2)) + [-1, -7])
            return DataLoader(a, batch_size=16, shuffle=True), None
        return make

    cases = {
        "in order": simple(batch_size=16),
        "shuffle": simple(batch_size=16, shuffle=True),
        "shuffle, drop_last": simple(batch_size=16, shuffle=True, drop_last=True),
        "batch size 1": simple(batch_size=1, shuffle=True),
        "batch larger than the data": simple(batch_size=500, shuffle=True),
        "batch larger than the data, drop_last": simple(batch_size=500, drop_last=True),
        "num_workers=2": simple(batch_size=16, shuffle=True, num_workers=2),
        "num_workers=2, in order": simple(batch_size=16, num_workers=2),
        "num_workers=2, persistent": simple(batch_size=16, shuffle=True, num_workers=2, persistent_workers=True),
        "num_workers=2, weighted sampler": lambda: (DataLoader(ds, batch_size=8, num_workers=2,
                                                    sampler=WeightedRandomSampler(torch.arange(1.0, 104.0), 60)), None),
        "loader generator": with_generator(batch_size=16, shuffle=True),
        "sampler with its own generator": sampler_with_generator,
        "random_split subset": split(False),
        "subset of a subset, negative indices": split(True),
        "RandomSampler with replacement": simple(batch_size=8, sampler=RandomSampler(ds, replacement=True, num_samples=70)),
        "WeightedRandomSampler": simple(batch_size=8, sampler=WeightedRandomSampler(torch.arange(1.0, 104.0), 60)),
        "SubsetRandomSampler": simple(batch_size=8, sampler=SubsetRandomSampler(list(range(0, 103, 2)))),
        "custom adapting sampler": lambda: (DataLoader(ds, batch_size=8, sampler=EveryThird()), None),
        "custom batch sampler": simple(batch_sampler=[[5, 1, 2], [0], [102, -1, 7, 7]]),
        "SequentialSampler object": simple(batch_size=10, sampler=SequentialSampler(ds)),
        "BatchSampler object": simple(batch_sampler=BatchSampler(RandomSampler(ds), 9, True)),
        "channels_last, transposed, 1 tensor": lambda: (DataLoader(TensorDataset(x_cl), batch_size=16, shuffle=True), None),
        "non-contiguous tensor": lambda: (DataLoader(TensorDataset(x_t, y), batch_size=16, shuffle=True), None),
        "tensor that requires grad": lambda: (DataLoader(TensorDataset(x.clone().requires_grad_(), y), batch_size=16), None),
    }
    print("1. fast_loader() against DataLoader: batches, layouts and random numbers")
    for name, make in cases.items():
        made = make()[0]
        reason = fast_loader_reason(made)
        results = []
        for stop in (None, 1):
            want, want_len = record(make, False, stop_after=stop)
            got, got_len = record(make, True, stop_after=stop)
            same = len(want) == len(got) and all(equal(a, b) for a, b in zip(want, got)) and want_len == got_len
            if not same:
                at = next((i for i, (a, b) in enumerate(zip(want, got)) if not equal(a, b)), None)
                results.append(f"stop={stop}: lengths {len(want)}/{len(got)}, first difference at {at}")
        check(name, reason is None and not results, reason or (results[0] if results else ""))

    batch = next(iter(fast_loader(DataLoader(TensorDataset(x, y), batch_size=4))))
    batch[0].zero_()
    check("a batch is a copy: changing it leaves the data alone", bool(x[:4].abs().sum() > 0))
    live = TensorDataset(torch.zeros(10, 2))
    fl = fast_loader(DataLoader(live, batch_size=5))
    next(iter(fl))
    live.tensors = (torch.ones(10, 2),)
    check("tensors replaced between epochs are picked up", bool(next(iter(fl))[0].eq(1).all()))
    check(".dataset, .batch_size and len() work", fl.dataset is live and fl.batch_size == 5 and len(fl) == 2)
    bad = fast_loader(DataLoader(TensorDataset(torch.zeros(3)), batch_sampler=[[5]]))
    try:
        list(bad)
        check("an index out of range raises IndexError", False)
    except (IndexError, RuntimeError) as e:
        check("an index out of range raises IndexError", isinstance(e, IndexError), type(e).__name__)

    print("2. anything it cannot copy exactly comes back unchanged")

    class Mine(TensorDataset):
        def __getitem__(self, i):
            return tuple(t[i] * 2 for t in self.tensors)

    class Plain(Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, i):
            return torch.zeros(2)

    class Stream(IterableDataset):
        def __iter__(self):
            yield torch.zeros(2)

    for name, loader in {
        "a TensorDataset subclass": DataLoader(Mine(x, y)),
        "a custom dataset": DataLoader(Plain()),
        "a subset of a custom dataset": DataLoader(Subset(Plain(), [0, 1])),
        "an iterable dataset": DataLoader(Stream()),
        "its own collate_fn": DataLoader(ds, collate_fn=lambda b: b),
        "batch_size=None": DataLoader(ds, batch_size=None),
        "workers with a custom sampler": DataLoader(ds, sampler=EveryThird(), num_workers=2),
        "workers with a custom batch sampler": DataLoader(ds, batch_sampler=[[0, 1]], num_workers=2),
        "workers with a generator= of your own": DataLoader(ds, shuffle=True, num_workers=2,
                                                            generator=torch.Generator()),
        "workers with a worker_init_fn": DataLoader(ds, num_workers=2, worker_init_fn=print),
        "not a DataLoader": [1, 2, 3],
    }.items():
        check(name, fast_loader(loader) is loader, str(fast_loader_reason(loader)))


# ------------------------------------------------------------------------ ParallelModel --
class Heavy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 32))

    def forward(self, x, scale=1.0):
        return {"out": self.net(x) * scale, "mean": x.mean()}


class Conv(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1),
                                 nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1))

    def forward(self, x):
        return self.net(x)


class Remembers(nn.Module):                      # writes an attribute: not safe in threads
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, 64)

    def forward(self, x):
        self.last = x
        return self.lin(self.last)


class Counts(nn.Module):                         # writes a buffer
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, 64)
        self.register_buffer("calls", torch.zeros(()))

    def forward(self, x):
        self.calls += 1
        return self.lin(x)


class Collects(nn.Module):                       # grows a list in place
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, 64)
        self.log = []

    def forward(self, x):
        self.log.append(x.shape)
        return self.lin(x)


def relative(a, b):
    return ((a - b).double().norm() / b.double().norm().clamp_min(1e-30)).item()


def parallel():
    print("3. ParallelModel: outputs, order and settings")
    torch.manual_seed(0)
    model = Heavy().eval()
    inputs = [torch.randn(1 + i % 5, 256) for i in range(70)]
    with torch.no_grad():
        want = [model(x) for x in inputs]
    flag = torch.backends.mkldnn.enabled
    pm = ParallelModel(model, inputs[:5], seconds=0.7, min_gain=0.0)   # force the workers
    check("workers are in use for this test", pm.parallel, pm.name)
    seen = set()
    handle = model.net[0].register_forward_hook(
        lambda m, i, o: seen.add((threading.current_thread().name.startswith("h618-worker"), torch.get_num_threads())))
    got = pm.map(inputs)
    handle.remove()
    check("each worker runs PyTorch on one thread", seen == {(True, 1)}, str(seen))
    worst = max(max(relative(g["out"], w["out"]), relative(g["mean"], w["mean"])) for g, w in zip(got, want))
    check("70 inputs of 5 sizes: right outputs in the right order",
          len(got) == 70 and all(g["out"].shape == w["out"].shape for g, w in zip(got, want)) and worst < 1e-5,
          f"worst {worst:.1e}")
    check("outputs are ordinary tensors the caller can change",
          not got[0]["out"].is_inference() and got[0]["out"].add_(1) is got[0]["out"])
    check("the main thread keeps its thread count", torch.get_num_threads() == 4, str(torch.get_num_threads()))
    other = []

    def fresh():
        torch.ones(200_000).sum()
        other.append(torch.get_num_threads())
    t = threading.Thread(target=fresh)
    t.start()
    t.join()
    check("a thread started later also gets the full count", other == [4], str(other))
    check("the oneDNN switch is restored", torch.backends.mkldnn.enabled == flag)
    kw = pm.map([{"x": inputs[0], "scale": 3.0}, (inputs[1], 2.0)])
    check("tuple and keyword inputs", relative(kw[0]["out"], want[0]["out"] * 3) < 1e-5
          and relative(kw[1]["out"], want[1]["out"] * 2) < 1e-5)
    check("empty input list", pm.map([]) == [])
    pulled = []

    def stream():
        for i, x in enumerate(inputs):
            pulled.append(i)
            yield x
    first = next(pm.imap(stream()))
    check("imap reads only a little ahead", len(pulled) == 8 * pm.workers
          and relative(first["out"], want[0]["out"]) < 1e-5, f"read {len(pulled)}")
    check("the switch is restored while a stream is paused", torch.backends.mkldnn.enabled == flag)
    one = pm(inputs[3])
    check("calling it directly runs one input", relative(one["out"], want[3]["out"]) < 1e-5)
    try:
        pm.map(inputs[:9] + [torch.randn(2, 99)] + inputs[:9])
        check("an error in a worker reaches the caller", False)
    except RuntimeError as e:
        check("an error in a worker reaches the caller", "shapes cannot be multiplied" in str(e), str(e)[:70])
    check("and the pool still works afterwards, switch restored",
          relative(pm.map(inputs[:3])[2]["out"], want[2]["out"]) < 1e-5 and torch.backends.mkldnn.enabled == flag)
    t0 = time.perf_counter()
    with torch.no_grad():
        for x in inputs * 3:
            model(x)
    a = time.perf_counter() - t0
    t0 = time.perf_counter()
    pm.map(inputs * 3)
    print(f"     for the record: 210 inputs ordinary {a:.2f} s, map() {time.perf_counter() - t0:.2f} s")
    pm.close()
    try:
        pm.map(inputs[:2])
        check("a closed pool says so", False)
    except RuntimeError:
        check("a closed pool says so", True)

    torch.manual_seed(0)
    conv = Conv().eval()
    images = [torch.randn(1, 3, 64 + 16 * (i % 3), 64) for i in range(24)]
    with torch.no_grad():
        want = [conv(x) for x in images]
    with ParallelModel(conv, images[:3], seconds=0.7) as pm:
        got = pm.map(images)
        print("     " + pm.report().replace("\n", "\n     "))
    worst = max(relative(g, w) for g, w in zip(got, want))
    check("convolution model, whatever was chosen: right outputs", worst < 1e-4, f"{pm.name}, worst {worst:.1e}")
    check("no worker threads are left behind",
          not [t for t in threading.enumerate() if t.name.startswith("h618-worker") and t.is_alive()])

    print("4. models that are not safe in threads run one at a time")
    for cls in (Remembers, Counts, Collects):
        pm = ParallelModel(cls().eval(), torch.randn(2, 64), seconds=0.2, min_gain=0.0)
        check(f"{cls.__name__}: no workers", not pm.parallel and pm.reason is not None, str(pm.reason))
        pm.close()
    from h618_torch import FastLinear, available
    if available():
        pm = ParallelModel(nn.Sequential(FastLinear(64, 64)).eval(), torch.randn(2, 64), seconds=0.2, min_gain=0.0)
        check("FastLinear: no workers", not pm.parallel, str(pm.reason))
        pm.close()
    for bad, kind in ((nn.Linear(4, 4), ValueError), (nn.Sequential(nn.Dropout(0.5)).train(), ValueError),
                      (lambda x: x, TypeError)):
        try:
            ParallelModel(bad, torch.randn(2, 4))
            check(f"refuses {type(bad).__name__} that is not ready", False)
        except kind as e:
            check(f"refuses {type(bad).__name__} that is not ready", True, str(e)[:60])


def main():
    loaders()
    parallel()
    print(f"{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
