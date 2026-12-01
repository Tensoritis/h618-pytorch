#!/usr/bin/env python3
"""tune_training() must leave everything as it found it and choose only options that train the
same way; labelled_cross_entropy() must equal the ordinary loss and gradients.

    python tests/test_training.py
"""
import collections
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from h618_torch import fuse_optimizer, labelled_cross_entropy, tune_training  # noqa: E402

torch.set_num_threads(4)
_fail = _checks = 0


def check(name, ok, detail=""):
    global _fail, _checks
    _checks += 1
    _fail += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))


def relative(a, b):
    return ((a - b).double().norm() / b.double().norm().clamp_min(1e-30)).item()


def conv_model():
    return nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.Dropout(0.2),
                         nn.Conv2d(16, 32, 3, 2, 1, groups=1), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 8 * 8, 10))


def classification(model, batch):
    x, y = batch
    return F.cross_entropy(model(x), y)


def leaves_alone():
    print("1. tune_training() leaves the model, the batch and the random numbers alone")
    torch.manual_seed(0)
    model = conv_model().train()
    x, y = torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))
    state = copy.deepcopy(model.state_dict())
    keep_x = x.clone()
    flag = torch.backends.mkldnn.enabled
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    tuned = tune_training(model, classification, (x, y), rounds=2, seconds=0.1)
    print("     " + tuned.report().replace("\n", "\n     "))
    check("random numbers afterwards are as before", torch.equal(torch.rand(3), expected))
    check("weights and BatchNorm statistics unchanged",
          all(torch.equal(v, model.state_dict()[k]) for k, v in state.items()))
    check("no gradients left on the model", all(p.grad is None for p in model.parameters()))
    check("still in training mode, contiguous",
          model.training and model[0].weight.is_contiguous())
    check("the batch is unchanged", torch.equal(x, keep_x) and x.is_contiguous())
    check("the oneDNN switch is restored", torch.backends.mkldnn.enabled == flag)
    check("a model with dropout can still be offered channels_last",
          all(r["status"] == "ok" for r in tuned.results), str([r["status"] for r in tuned.results]))
    check("the dropout of the user's model is still switched on", model[3].training)
    plain = [r for r in tuned.results if not r.get("kernels")]
    check("four plain options for a convolution model (plus two with the NEON kernels, when built)",
          len(plain) == 4 and len(tuned.results) in (4, 6), str([r["name"] for r in tuned.results]))
    check("every option kept passed the comparison",
          all(r["grad_diff"] <= 2e-3 for r in tuned.results if r["status"] == "ok"))
    check("the chosen option is a passing one",
          next(r for r in tuned.results if r["name"] == tuned.name)["status"] == "ok" and tuned.speedup >= 1.0)
    return model, state, (x, y)


def trains_the_same(model, state, batch):
    print("2. training with each option, through prepare(), batch() and settings()")
    from h618_torch.training import TunedTraining

    def without_dropout():                     # its mask depends on the memory layout
        m = conv_model()
        m[3].p = 0.0
        return m

    def train(tuned, fuse):
        m = without_dropout()
        m.load_state_dict(state)
        m = tuned.prepare(m).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        if fuse:
            opt = fuse_optimizer(opt)
        torch.manual_seed(7)
        before = torch.backends.mkldnn.enabled
        losses = []
        with tuned.settings():
            inside = torch.backends.mkldnn.enabled
            for _ in range(5):
                b = tuned.batch(batch)
                opt.zero_grad()
                loss = classification(m, b)
                loss.backward()
                opt.step()
                losses.append(loss.item())
        ok = inside == tuned.onednn and torch.backends.mkldnn.enabled == before
        return torch.tensor(losses), ok, m, b

    base = {"name": "default", "onednn": True, "channels_last": False}
    want, ok, _, _ = train(TunedTraining(base, 1.0, []), False)
    check("default settings: switch applied and restored", ok)
    for onednn in (True, False):
        for last in (False, True):
            for fuse in (False, True):
                row = {"name": f"onednn={onednn} channels_last={last} fused={fuse}", "onednn": onednn, "channels_last": last}
                got, ok, m, b = train(TunedTraining(row, 1.0, []), fuse)
                layout = (b[0].is_contiguous(memory_format=torch.channels_last)
                          and m[0].weight.is_contiguous(memory_format=torch.channels_last)) if last else b[0].is_contiguous()
                check(f"{row['name']}: same losses over 5 steps", ok and layout and relative(got, want) < 2e-3,
                      f"{relative(got, want):.1e}")


def other_models():
    print("3. other kinds of model and batch")
    torch.manual_seed(0)

    class Seq(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(8, 32, batch_first=True)
            self.out = nn.Linear(32, 1)

        def forward(self, x):
            return self.out(self.rnn(x)[0][:, -1])

    Batch = collections.namedtuple("Batch", "x y")
    batch = Batch(torch.randn(16, 20, 8), torch.randn(16, 1))
    tuned = tune_training(Seq(), lambda m, b: F.mse_loss(m(b.x), b.y), batch, rounds=1, seconds=0.1)
    check("a GRU with a namedtuple batch: two options", len(tuned.results) == 2, tuned.name)
    check("batch() returns the same batch without channels_last", tuned.batch(batch) is batch)

    frozen = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
    frozen[0].requires_grad_(False)
    data = {"x": torch.randn(4, 16), "y": torch.randn(4, 4)}
    tuned = tune_training(frozen, lambda m, b: F.mse_loss(m(b["x"]), b["y"]), data, rounds=1, seconds=0.05)
    check("a frozen layer and a dict batch", all(r["status"] == "ok" for r in tuned.results))
    emb = nn.Sequential(nn.EmbeddingBag(100, 8, sparse=True), nn.Linear(8, 1))
    tuned = tune_training(emb, lambda m, b: m(b).square().mean(), torch.randint(0, 100, (8, 4)), rounds=1, seconds=0.05)
    check("sparse gradients are compared too", all(r["status"] == "ok" for r in tuned.results))

    def inplace(m, b):
        b["x"].mul_(2)
        return F.mse_loss(m(b["x"]), b["y"])
    keep = data["x"].clone()
    tuned = tune_training(frozen, inplace, data, rounds=1, seconds=0.05)
    check("a loss that edits its batch in place does not drift", torch.equal(data["x"], keep)
          and all(r["status"] == "ok" for r in tuned.results))

    extra = []                                 # a comparison that must fail
    def drifting(m, b):
        extra.append(torch.backends.mkldnn.enabled)
        return m(b).square().mean() * (1.0 if extra[-1] else 1.5)
    tuned = tune_training(nn.Linear(8, 8), drifting, torch.randn(4, 8), rounds=1, seconds=0.02)
    check("an option whose gradients differ is rejected and not chosen",
          tuned.onednn and tuned.results[1]["status"].startswith("rejected"), tuned.results[1]["status"])

    calls = [0]

    def unstable(m, b):
        calls[0] += 1
        return m(b).square().mean() * calls[0]
    for name, args, kind in (
            ("a loss that changes between identical steps is refused", (nn.Linear(4, 4), unstable, torch.randn(2, 4)), ValueError),
            ("a model with nothing to train is refused",
             (nn.Linear(4, 4).requires_grad_(False), lambda m, b: m(b).sum(), torch.randn(2, 4)), ValueError),
            ("something that is not a module is refused", (len, None, None), TypeError)):
        before = torch.backends.mkldnn.enabled
        try:
            tune_training(*args, rounds=1, seconds=0.02)
            check(name, False)
        except kind as error:
            check(name, torch.backends.mkldnn.enabled == before, str(error)[:60])
    tuned = tune_training(frozen, lambda m, b: F.mse_loss(m(b["x"]), b["y"]), data, rounds=1, seconds=0.05,
                          min_gain=1e9)
    check("with an impossible min_gain the default is kept", tuned.name == tuned.results[0]["name"] and tuned.speedup == 1.0)


def loss_function():
    print("4. labelled_cross_entropy() against F.cross_entropy")
    torch.manual_seed(0)
    head = nn.Linear(32, 500, bias=True)
    base = torch.randn(3, 17, 32)
    weight = torch.rand(500) + 0.1
    for share in (0.1, 0.6, 1.0):
        labels = torch.randint(0, 500, (3, 17))
        labels[torch.rand(3, 17) >= share] = -100
        labels[0, 0] = 3
        for kw in ({}, {"reduction": "sum"}, {"label_smoothing": 0.1}, {"weight": weight},
                   {"weight": weight, "label_smoothing": 0.2}):
            outcomes = []
            for ours in (False, True):
                h = base.clone().requires_grad_()
                head.zero_grad()
                loss = (labelled_cross_entropy(head, h, labels, **kw) if ours else
                        F.cross_entropy(head(h).flatten(0, 1), labels.flatten(), **kw))
                loss.backward()
                outcomes.append((loss.detach(), head.weight.grad.clone(), head.bias.grad.clone(), h.grad.clone()))
            worst = max(relative(b, a) for a, b in zip(*outcomes))
            check(f"{int(share * 100)}% labelled {sorted(kw) or ['mean']}", worst < 1e-5, f"{worst:.1e}")
    labels = torch.full((3, 17), 7)
    labels[1] = -1
    a = F.cross_entropy(head(base).flatten(0, 1), labels.flatten(), ignore_index=-1)
    check("a different ignore_index", relative(labelled_cross_entropy(head, base, labels, ignore_index=-1), a) < 1e-6)
    nothing = torch.full((3, 17), -100)
    a = F.cross_entropy(head(base).flatten(0, 1), nothing.flatten())
    b = labelled_cross_entropy(head, base, nothing)
    check("nothing labelled: the same as PyTorch", bool(torch.isnan(a)) == bool(torch.isnan(b))
          and (bool(torch.isnan(a)) or torch.equal(a, b)), f"{a.item()} / {b.item()}")
    for kw, labels in (({"reduction": "none"}, torch.zeros(3, 17, dtype=torch.long)), ({}, torch.zeros(3, 4, dtype=torch.long))):
        try:
            labelled_cross_entropy(head, base, labels, **kw)
            check("bad arguments are refused", False)
        except ValueError as error:
            check("bad arguments are refused", True, str(error)[:60])


def memory_safety():
    print("5. memory: ask first, skip what does not fit, give memory back")
    from h618_torch import memory
    free = memory.available()
    check("MemAvailable is readable", free is None or free > 0, f"{(free or 0) >> 20} MB")
    gained = memory.release()
    check("release() runs", gained is None or isinstance(gained, int))
    start = memory.peak_reset()
    blob = torch.empty(32 << 20, dtype=torch.uint8).fill_(1)
    peak = memory.peak_since(start)
    check("peak_since sees a 32 MB allocation", peak is None or peak >= 28 << 20,
          f"{(peak or 0) >> 20} MB")
    del blob
    check("tensors_bytes counts a module", memory.tensors_bytes(nn.Linear(10, 10)) == 440)
    model = conv_model().train()
    batch = (torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,)))
    if free is not None:
        try:
            tune_training(model, classification, batch, reserve_mb=1 << 30, rounds=1, seconds=0.05)
            check("an impossible reserve is refused with MemoryError", False)
        except MemoryError as e:
            check("an impossible reserve is refused with MemoryError", "MB free" in str(e))
    # options that do not fit are skipped and named, the default still runs and is chosen
    real = memory.available
    calls = {"n": 0}

    def shrinking():
        calls["n"] += 1
        return real() if calls["n"] <= 2 else 1 << 20      # the board "runs out" after the first option
    memory.available = shrinking
    try:
        tuned = tune_training(model, classification, batch, reserve_mb=8, rounds=1, seconds=0.05)
    finally:
        memory.available = real
    skipped = [r for r in tuned.results if r["status"].startswith("skipped")]
    check("options that do not fit are skipped, with the reason", len(skipped) >= 1
          or memory.peak_reset() is None, [r["status"][:40] for r in tuned.results])
    check("the default is kept when the rest are skipped", tuned.name == "oneDNN on"
          or not skipped, tuned.name)
    # a normal run keeps working and skips nothing on a board with room
    tuned = tune_training(model, classification, batch, rounds=1, seconds=0.05)
    check("with room, nothing is skipped",
          all(not r["status"].startswith("skipped") for r in tuned.results))


def main():
    trains_the_same(*leaves_alone())
    other_models()
    loss_function()
    memory_safety()
    print(f"{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
