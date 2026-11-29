"""What tune_training() picks on each model, then whole training steps (with the optimizer)
timed again, alternating default PyTorch with the choice plus fuse_optimizer(). Also: sparse
embedding gradients, with tables small enough for a 1 GB board.

    python training_tuner.py <repo> <model:batch>...        one process per model
    python training_tuner.py <repo> embed
"""
import contextlib
import os
import statistics
import subprocess
import sys
import time

from more_probe import cool
from patterns_probe import run_guarded


def make(key, batch):
    """(model, loss_fn, batch)"""
    import torch
    from torch import nn
    import torch.nn.functional as F

    import bench_models as bm
    from patterns_probe import _unet
    from sweep import extra_models
    torch.manual_seed(0)
    if key in ("unet", "unet-transpose"):
        model = _unet(torch, nn, key == "unet-transpose")
        data = (torch.randn(batch, 3, 64, 64),)
        return model, lambda m, b: m(b[0]).square().mean(), data
    if key == "mobilenet":
        model = extra_models(torch, nn)["mobilenet"][0]()
        return model, lambda m, b: F.cross_entropy(m(b[0]), b[1]), (torch.randn(batch, 3, 96, 96),
                                                                    torch.randint(0, 1000, (batch,)))
    if key in ("gru", "gru-small", "lstm-small"):
        feat, hidden, layers, seq, cls = {"gru": (256, 512, 2, 64, nn.GRU), "gru-small": (40, 128, 1, 101, nn.GRU),
                                          "lstm-small": (8, 64, 1, 96, nn.LSTM)}[key]

        class Recurrent(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = cls(feat, hidden, layers, batch_first=True)
                self.out = nn.Linear(hidden, 12)

            def forward(self, x):
                return self.out(self.rnn(x)[0][:, -1])
        return Recurrent(), lambda m, b: F.cross_entropy(m(b[0]), b[1]), (torch.randn(batch, seq, feat),
                                                                          torch.randint(0, 12, (batch,)))
    build, inputs = bm.CASES[key][1], bm.CASES[key][2]
    model = build()
    torch.manual_seed(1)
    return model, lambda m, b: m(*b).square().mean(), tuple(inputs(batch))


def one(spec):
    import torch

    from h618_torch import fuse_optimizer, tune_training, unfuse_optimizer
    torch.set_num_threads(4)
    key, batch = spec.split(":")
    model, loss_fn, data = make(key, int(batch))
    model.train()
    t0 = time.perf_counter()
    tuned = tune_training(model, loss_fn, data)
    took = time.perf_counter() - t0
    print(f"--- {spec}  (search took {took:.0f} s)")
    print(tuned.report(), flush=True)

    # whole steps, taking turns. One model and one optimizer, to fit in 1 GB: the memory
    # format and fused flag are switched, and the optimizer starts afresh each turn
    sides = {"default": [], "tuned": []}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for _ in range(3):
        for name, times in sides.items():
            cool()
            opt.state.clear()
            opt.zero_grad(set_to_none=True)
            layout = torch.channels_last if name == "tuned" and tuned.channels_last else torch.contiguous_format
            model.to(memory_format=layout)
            (fuse_optimizer if name == "tuned" else unfuse_optimizer)(opt)
            context = tuned.settings() if name == "tuned" else contextlib.nullcontext()
            m = model
            with context:
                b = tuned.batch(data) if name == "tuned" else data
                spent, steps = 0.0, -1                       # the first step is a warm-up
                while steps < 2 or spent < 1.5:
                    t0 = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    loss_fn(m, b).backward()
                    opt.step()
                    if steps >= 0:
                        times.append(time.perf_counter() - t0)
                        spent += times[-1]
                    steps += 1
    d, t = (statistics.median(sides[n]) * 1e3 for n in ("default", "tuned"))
    print(f"TUNE {spec:20s} whole AdamW step: default {d:9.1f} ms -> tuned + fused {t:9.1f} ms  "
          f"{d / t:5.2f}x  chose: {tuned.name}", flush=True)


if __name__ == "__main__":
    repo = os.path.abspath(sys.argv[1])
    sys.path[:0] = [repo, os.path.join(repo, "bench"), os.path.join(repo, "probe")]
    probe = os.path.join(repo, "probe")
    if sys.argv[2] == "one":
        one(sys.argv[3])
    elif sys.argv[2] == "embed":
        for vocab, dim in ((100000, 32), (200000, 16)):
            for optimizer in ("sgd", "adam"):
                for sparse in ("0", "1"):
                    run_guarded([sys.executable, "-u", os.path.join(probe, "patterns_probe.py"), repo, "embed-one",
                                 str(vocab), str(dim), optimizer, sparse], 600)
    else:
        for spec in sys.argv[2:]:
            cool()
            code = run_guarded([sys.executable, "-u", os.path.abspath(__file__), repo, "one", spec], 900)
            if code:
                print(f"TUNE {spec} failed with exit code {code}", flush=True)
