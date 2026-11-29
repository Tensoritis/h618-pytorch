#!/usr/bin/env python3
"""optimize() must never trade a right answer for a fast one, and must leave no trace.

    python tests/test_optimize.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch import nn  # noqa: E402

from h618_torch import optimize  # noqa: E402

_fail = _checks = 0


def check(name, cond, detail=""):
    global _fail, _checks
    _checks += 1
    _fail += not cond
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def switches():
    return (torch.backends.mkldnn.enabled, torch.jit.onednn_fusion_enabled(),
            torch.backends.quantized.engine, os.environ.get("TORCH_MKLDNN_MATMUL_MIN_DIM"))


def stock(model, *args):
    with torch.no_grad():
        return model(*args)


def row(opt, name):
    return next((r for r in opt.results if r["name"] == name), None)


class Mixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.dw = nn.Conv2d(16, 16, 3, padding=1, groups=16)
        self.bn = nn.BatchNorm2d(16)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16 * 24 * 24, 256), nn.ReLU(),
                                  nn.Linear(256, 10))

    def forward(self, x):
        return self.head(self.bn(self.dw(torch.relu(self.conv(x)))))


class Branch(nn.Module):
    """Which layer runs depends on the input's values: a trace records only one of them."""

    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(256, 256), nn.Linear(256, 256)

    def forward(self, x):
        return self.a(x) if x.sum() > 0 else self.b(x)


class Lengths(nn.Module):
    """A Python loop over the sequence length: a trace fixes the number of iterations."""

    def __init__(self):
        super().__init__()
        self.cell = nn.Linear(64, 64)

    def forward(self, x):
        h = torch.zeros(x.shape[0], 64)
        for t in range(x.shape[1]):
            h = torch.tanh(self.cell(x[:, t]) + h)
        return {"last": h, "steps": x.shape[1]}


class Loop(Lengths):
    """The same loop with a plain tensor output, which tracing accepts."""

    def forward(self, x):
        return super().forward(x)["last"]


class Noisy(nn.Module):
    def forward(self, x):
        return x + torch.randn_like(x)


class Stateful(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x * self.calls


def main():
    torch.manual_seed(0)
    before = switches()

    print("a convolution + linear model")
    model = Mixed().eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.randn(2, 3, 24, 24)
    opt = optimize(model, x, seconds=0.1)
    print(opt.report())
    check("output matches stock", rel(opt(x), stock(model, x)) <= 1e-4, opt.name)
    check("the chosen candidate passed its check", row(opt, opt.name)["status"] == "ok")
    check("never slower than stock by its own timing", opt.speedup >= 1.0, f"{opt.speedup:.2f}x")
    check("switches restored", switches() == before)
    check("weights unchanged", all(torch.equal(v, model.state_dict()[k]) for k, v in state.items()))
    check("memory layout unchanged", model.conv.weight.is_contiguous())
    check("no hooks left on the model", all(not m._forward_hooks and not m._forward_pre_hooks
                                            for m in model.modules()))
    check("INT8 not tried unless asked", not any("int8" in r["name"] for r in opt.results))

    print("every candidate, one at a time: switches and output")
    names = [r["name"] for r in optimize(model, x, seconds=0.01, int8=True).results]
    for name in names[1:]:
        one = optimize(model, x, seconds=0.05, int8=True, candidates=[name], min_gain=0.0)
        r = row(one, name)
        if r["status"].startswith("failed"):
            print(f"  --   {name}: {r['status']}")
            continue
        limit = 0.05 if "int8" in name else 1e-4
        y = one(x)
        check(f"{name}: kept only if it matches, switches restored",
              (one.name != name or rel(y, stock(model, x)) <= limit) and switches() == before,
              f"diff {r['diff']:.1e} {r['status']}")

    print("an exception inside the model must not leave switches changed")
    only = optimize(model, x, seconds=0.05, candidates=["onednn-conv-only"], min_gain=0.0)
    try:
        only(torch.randn(2, 5, 24, 24))
        raised = False
    except RuntimeError:
        raised = True
    check("raised, switches restored, hooks removed",
          raised and switches() == before
          and all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))

    print("value-dependent branches")
    model = Branch().eval()
    pos, neg = torch.rand(4, 256), -torch.rand(4, 256)
    opt = optimize(model, [pos, neg], seconds=0.1)
    for label, v in (("positive input", pos), ("negative input", neg)):
        check(label, rel(opt(v), stock(model, v)) <= 1e-4, opt.name)
    jit = [r for r in opt.results if "jit" in r["name"] and r["diff"] is not None]
    check("every traced candidate was rejected", all("rejected" in r["status"] for r in jit),
          f"{len(jit)} traced")
    safe = optimize(model, pos, trace=False, seconds=0.05)
    check("trace=False offers no traced candidate",
          not any("jit" in r["name"] for r in safe.results))

    print("shapes that were not verified")
    model = Lengths().eval()
    short = torch.randn(2, 8, 64)
    opt = optimize(model, short, seconds=0.1)
    for label, v in (("verified shape", short), ("longer sequence", torch.randn(2, 31, 64)),
                     ("other batch size", torch.randn(7, 8, 64))):
        got, want = opt(v), stock(model, v)
        check(label, got["steps"] == want["steps"] and rel(got["last"], want["last"]) <= 1e-4)
    print("a chosen trace must not serve shapes it was not verified on")
    model = Loop().eval()
    forced = optimize(model, short, seconds=0.05, candidates=["jit-freeze"], min_gain=0.0)
    check("the trace was chosen (so the next checks mean something)", forced.name == "jit-freeze",
          f"{forced.name}; {row(forced, 'jit-freeze')['status']}")
    for label, v in (("verified shape through the trace", short),
                     ("longer sequence", torch.randn(2, 31, 64)),
                     ("shorter sequence", torch.randn(2, 3, 64))):
        check(label, rel(forced(v), stock(model, v)) <= 1e-4)
    check("the fallback is not traced", "jit" not in forced.fallback_name, forced.fallback_name)
    with torch.no_grad():                   # prove the danger: the raw trace gets this wrong
        raw = torch.jit.trace(model, short, check_trace=False)
        longer = torch.randn(2, 31, 64)
        check("a raw trace really is wrong on the longer sequence",
              rel(raw(longer), model(longer)) > 1e-2, f"err {rel(raw(longer), model(longer)):.2f}")

    print("what optimize() refuses")
    for label, m in (("training mode", nn.Linear(8, 8)),
                     ("state in forward", Stateful().eval())):
        try:
            optimize(m, torch.ones(4, 8), seconds=0.02, trace=False)
            check(label, False, "accepted")
        except ValueError as e:
            check(label, True, str(e)[:60])

    print("randomness in forward")
    model = Noisy().eval()
    x = torch.ones(4, 8)
    opt = optimize(model, x, seconds=0.02)
    torch.manual_seed(5)
    got = opt(x)
    torch.manual_seed(5)
    check("the same seed gives the same result as stock", rel(got, model(x)) <= 1e-4, opt.name)
    check("switches restored at the end", switches() == before)

    print("tolerance")
    model = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512)).eval()
    x = torch.randn(4, 512)
    strict = optimize(model, x, tolerance=0.0, seconds=0.05)
    check("tolerance=0 still returns an exact match", torch.equal(strict(x), stock(model, x)),
          strict.name)
    keyword = optimize(model, {"input": x}, seconds=0.05)
    check("keyword inputs", rel(keyword(input=x), stock(model, x)) <= 1e-4, keyword.name)

    print(f"\n{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
