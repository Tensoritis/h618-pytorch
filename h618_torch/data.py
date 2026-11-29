"""fast_loader(): the same batches as DataLoader, for data that is already in tensors.

    from h618_torch import fast_loader

    loader = fast_loader(DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True))
    for xb, yb in loader:
        ...

DataLoader fetches such a dataset one sample at a time in Python and then stacks the samples.
Picking the whole batch out of the tensors in one operation made fetching 5x to 15x faster on
the H618, and whole training epochs of small models 1.1x to 2.6x faster, with bit-identical
weights (results/workflows-speed.txt).

It is a drop-in only when it can be exact: the same batches in the same order, as new
contiguous tensors in a list, and the same use of PyTorch's random numbers, so that dropout
and everything else after it sees the same values as before. That holds for a TensorDataset,
or a Subset of one (what random_split() returns), with the default collate function. Any
sampler works with num_workers=0. With workers, DataLoader reads ahead in its sampler, which
is reproduced only for PyTorch's own samplers (what shuffle= gives you) without a generator= of
your own. For anything else you get your own DataLoader back, unchanged, and
fast_loader_reason() says why.

No worker processes are started: there is nothing left for them to do. pin_memory is ignored.

If your per-sample work is in __getitem__ (an image transform, say), this cannot move it for
you. Doing it on the whole batch inside the training loop was about 5x faster in our test.
"""
import torch
from torch.utils.data import (BatchSampler, DataLoader, RandomSampler, SequentialSampler, Subset,
                              SubsetRandomSampler, TensorDataset, WeightedRandomSampler)
from torch.utils.data.dataloader import default_collate

__all__ = ["fast_loader", "fast_loader_reason", "FastTensorLoader"]

# samplers whose whole order is fixed once iteration starts, so it can be taken in one go
_FIXED_ORDER = (SequentialSampler, RandomSampler, SubsetRandomSampler, WeightedRandomSampler)


def _unwrap(dataset):
    """(TensorDataset, [Subset, ...]) or (None, None). Exact types only: a subclass may do
    something of its own in __getitem__."""
    subsets = []
    while type(dataset) is Subset:
        subsets.append(dataset)
        dataset = dataset.dataset
    return (dataset, subsets) if type(dataset) is TensorDataset else (None, None)


def _fixed_order(batch_sampler):
    """True if the sampler's whole order is settled as soon as iteration starts."""
    return (type(batch_sampler) is BatchSampler and type(batch_sampler.sampler) in _FIXED_ORDER
            and getattr(batch_sampler.sampler, "generator", None) is None)


def fast_loader_reason(loader):
    """None if fast_loader() can replace `loader` exactly, else why not."""
    if type(loader) is not DataLoader:
        return f"not a plain DataLoader ({type(loader).__name__})"
    if loader.collate_fn is not default_collate:
        return "it has its own collate_fn"
    if loader.batch_sampler is None:
        return "automatic batching is off (batch_size=None)"
    dataset, _ = _unwrap(loader.dataset)
    if dataset is None:
        return f"the dataset is not a TensorDataset or a Subset of one ({type(loader.dataset).__name__})"
    if any(t.layout is not torch.strided or t.device.type != "cpu" for t in dataset.tensors):
        return "the tensors are not ordinary CPU tensors"
    if loader.num_workers:
        if not _fixed_order(loader.batch_sampler):
            return ("with num_workers > 0 DataLoader reads ahead in its sampler, which is only "
                    "reproduced for PyTorch's own samplers: set num_workers=0")
        if loader.worker_init_fn is not None:
            return "it has a worker_init_fn"
    return None


class FastTensorLoader:
    """What fast_loader() returns. Iterate it like the DataLoader it wraps (`.loader`)."""

    def __init__(self, loader):
        self.loader = loader
        self._started = False

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):                 # .dataset, .batch_size, .sampler, ...
        if name == "loader":
            raise AttributeError(name)
        return getattr(self.loader, name)

    def __iter__(self):
        loader = self.loader
        # DataLoader draws one number when it makes an iterator, even without workers.
        # persistent_workers keeps the first iterator, so later epochs draw nothing.
        if not (self._started and loader.num_workers and loader.persistent_workers):
            torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
        self._started = True
        if loader.num_workers:           # workers are fed at once: the order is drawn now
            return self._batches(self._order())
        return self._batches(None)

    def _order(self):
        """All batches of indices of a fixed-order sampler, drawing its random numbers."""
        batch_sampler = self.loader.batch_sampler
        order = torch.tensor(list(batch_sampler.sampler), dtype=torch.int64)
        size, count = batch_sampler.batch_size, len(order)
        stop = count - count % size if batch_sampler.drop_last else count
        return (order[start:start + size] for start in range(0, stop, size))

    def _batches(self, batches):
        loader = self.loader
        dataset, subsets = _unwrap(loader.dataset)
        tensors = dataset.tensors
        # one index tensor per Subset level, outermost first; read each epoch, they may change
        levels = [torch.as_tensor(subset.indices, dtype=torch.int64) for subset in subsets]

        if batches is None:          # without workers nothing is drawn before the first batch
            if _fixed_order(loader.batch_sampler):
                batches = self._order()
            else:   # follow the sampler step by step: it may adapt, or share a generator
                batches = (torch.tensor(b, dtype=torch.int64) for b in loader.batch_sampler)

        for index in batches:
            for level in levels:                 # as Subset does, negative indices included
                index = level[index]
            yield [_take(t, index) for t in tensors]


def _take(tensor, index):
    # stacking samples always gives a new, contiguously laid out tensor
    if tensor.is_contiguous() and not tensor.requires_grad and index.numel() and int(index.min()) >= 0:
        return torch.index_select(tensor, 0, index)
    return tensor[index].contiguous()


def fast_loader(loader):
    """An exact, much faster stand-in for `loader`, or `loader` itself if there is none."""
    return FastTensorLoader(loader) if fast_loader_reason(loader) is None else loader
