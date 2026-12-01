#!/usr/bin/env python3
"""The hand-written NEON training kernels (conv, depthwise, batch-norm+ReLU, max-pool, GELU/SiLU, global
average pool, cross-entropy) must give the same outputs and gradients as torch, fall back cleanly where
they do not apply, and patch()/unpatch() must leave modules as they were. Needs `sh csrc/build.sh` first.

    python tests/test_kernels.py
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from h618_torch import conv, nnops, trainops  # noqa: E402

torch.set_num_threads(4)
_fail = _checks = 0


def check(name, ok, detail=""):
    global _fail, _checks
    _checks += 1
    _fail += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))


def rel(a, b):
    return ((a - b).abs().max() / max(1.0, b.abs().max())).item()


def grads(fn, params, dy):
    ps = [p.detach().clone().requires_grad_(True) for p in params]
    out = fn(*ps)
    out.backward(dy)
    return out.detach(), [p.grad for p in ps]


def same(name, mine, ref, params, dy, tol=2e-4):
    o1, g1 = grads(mine, params, dy)
    o2, g2 = grads(ref, params, dy)
    e = max([rel(o1, o2)] + [rel(a, b) for a, b in zip(g1, g2)])
    check(name, e < tol, f"max rel err {e:.1e}")


print("native libraries:", conv.available(), nnops.available(), trainops.available())
check("all three native libraries loaded", conv.available() and nnops.available() and trainops.available())
torch.manual_seed(0)

print("\nconvolution")
CONFIGS = [  # N, Cin, Cout, H, W, k, stride, pad, groups
    (2, 5, 7, 9, 9, 3, 1, 1, 1), (2, 8, 16, 13, 11, 3, 2, 1, 1), (1, 3, 8, 17, 17, 5, 1, 2, 1), (2, 16, 16, 12, 12, 3, 1, 0, 1),
    (3, 6, 6, 10, 10, 3, 2, 1, 6), (2, 4, 4, 15, 15, 3, 1, 1, 4), (1, 7, 7, 8, 8, 3, 1, 1, 7),
    (2, 6, 8, 9, 9, 1, 1, 0, 1),        # 1x1: falls back to torch
    (2, 6, 8, 9, 9, 3, 1, 1, 2),        # grouped, not depthwise: torch
    (1, 300, 8, 6, 6, 3, 1, 1, 1),      # deep (K > 1152): torch
]
for (N, ci, co, H, W, k, s, p, g) in CONFIGS:
    x = torch.randn(N, ci, H, W)
    w = torch.randn(co, ci // g, k, k) * 0.3
    b = torch.randn(co)
    OH, OW = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    dy = torch.randn(N, co, OH, OW)
    same(f"conv N{N} {ci}->{co} {H}x{W} k{k} s{s} p{p} g{g}", lambda x, w, b: conv.conv2d(x, w, b, s, p, 1, g),
         lambda x, w, b: F.conv2d(x, w, b, s, p, 1, g), [x, w, b], dy)
x = torch.randn(2, 4, 9, 9)
w = torch.randn(6, 4, 3, 3)
same("conv no bias", lambda x, w: conv.conv2d(x, w, None, 1, 1), lambda x, w: F.conv2d(x, w, None, 1, 1), [x, w], torch.randn(2, 6, 9, 9))
same("conv dilation 2 (falls back)", lambda x, w: conv.conv2d(x, w, None, 1, 2, 2), lambda x, w: F.conv2d(x, w, None, 1, 2, 2), [x, w], torch.randn(2, 6, 9, 9))
xt = torch.randn(2, 9, 9, 4).permute(0, 3, 1, 2)
check("non-contiguous input", rel(conv.conv2d(xt, w, None, 1, 1), F.conv2d(xt, w, None, 1, 1)) < 1e-4)
check("float64 falls back", conv.conv2d(x.double(), w.double(), None, 1, 1).dtype == torch.float64)
check("string padding falls back", conv.conv2d(x, w, None, 1, "same").shape == (2, 6, 9, 9))

print("\nbatch-norm + ReLU + max-pool")


def make():
    torch.manual_seed(3)
    return nn.Sequential(nn.Conv2d(3, 8, 3, 1, 1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(8, 8, 3, 1, 1, groups=8), nn.BatchNorm2d(8), nn.MaxPool2d(2),
                         nn.Conv2d(8, 8, 1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 3 * 3, 5))


a, b = make(), make()
n = conv.patch(b) + nnops.patch(b)
check("patch counted modules", n >= 6, f"{n}")
for step in range(3):
    xx = torch.randn(4, 3, 13, 13)
    yy = torch.randint(0, 5, (4,))
    for m in (a, b):
        m.zero_grad()
        F.cross_entropy(m(xx), yy).backward()
    ge = max(rel(q.grad, p.grad) for p, q in zip(a.parameters(), b.parameters()))
    check(f"train step {step}: gradients equal torch", ge < 2e-4, f"{ge:.1e}")
for i in (1, 5):
    check(f"BN {i} running stats equal torch", rel(b[i].running_mean, a[i].running_mean) < 1e-5 and rel(b[i].running_var, a[i].running_var) < 1e-5
          and b[i].num_batches_tracked == a[i].num_batches_tracked)
a.eval()
b.eval()
xx = torch.randn(2, 3, 13, 13)
check("eval mode output equals torch", rel(b(xx), a(xx)) < 1e-4)
conv.unpatch(b)
nnops.unpatch(b)
check("unpatch restores forwards", all("forward" not in m.__dict__ for m in b.modules()))
mp = nn.MaxPool2d(2)
nnops.patch(nn.Sequential(mp))
xz = torch.zeros(1, 2, 6, 6, requires_grad=True)       # all ties: first element must win, like torch
mp(xz).sum().backward()
xr = torch.zeros(1, 2, 6, 6, requires_grad=True)
F.max_pool2d(xr, 2).sum().backward()
check("max-pool tie-breaking equals torch", torch.equal(xz.grad, xr.grad))
check("max-pool odd size", nnops._MaxPool2.apply(torch.randn(1, 1, 7, 9)).shape == (1, 1, 3, 4))
check("max-pool ceil_mode falls back", nn.Sequential(nn.MaxPool2d(2, ceil_mode=True))(torch.randn(1, 1, 7, 7)).shape == (1, 1, 4, 4))

print("\ndeepcopy of a patched model")
src = make()
conv.patch(src)
nnops.patch(src)
dup = copy.deepcopy(src)
xx = torch.randn(2, 3, 13, 13)
before = src(xx).detach().clone()
with torch.no_grad():
    for p in dup.parameters():
        p.add_(1.0)                      # changing the copy must not change the original
check("deepcopy of a patched model does not share weights", torch.equal(src(xx).detach(), before) and not torch.equal(dup(xx).detach(), before))
check("deepcopy keeps its own patch (forward is bound to the copy)", all(m.forward.__self__ is m for m in dup.modules() if "forward" in m.__dict__))

print("\nGELU, SiLU, global average pool, cross-entropy")
x = torch.randn(1000) * 3
dy = torch.randn(1000)
same("gelu (erf)", trainops.gelu, F.gelu, [x], dy)
same("gelu (tanh)", lambda t: trainops.gelu(t, "tanh"), lambda t: F.gelu(t, approximate="tanh"), [x], dy)
same("silu", trainops.silu, F.silu, [x], dy)
big = torch.tensor([-60.0, -20.0, 0.0, 20.0, 60.0])
check("gelu/silu extremes finite", all(torch.isfinite(f(big.requires_grad_())).all() for f in (trainops.gelu, trainops.silu)))
same("global average pool", trainops.global_avg_pool, lambda t: F.adaptive_avg_pool2d(t, 1), [torch.randn(3, 5, 7, 6)], torch.randn(3, 5, 1, 1))
z = torch.randn(32, 200) * 4
lab = torch.randint(0, 200, (32,))
same("cross-entropy", lambda t: trainops.cross_entropy(t, lab), lambda t: F.cross_entropy(t, lab), [z], torch.tensor(1.0))
lab2 = lab.clone()
lab2[::3] = -100
same("cross-entropy with ignored labels", lambda t: trainops.cross_entropy(t, lab2), lambda t: F.cross_entropy(t, lab2), [z], torch.tensor(1.0))
zz = z.clone().requires_grad_()
loss0 = trainops.cross_entropy(zz, torch.full((32,), -100))
loss0.backward()
check("cross-entropy: every label ignored gives 0 loss and 0 gradient", loss0.item() == 0.0 and zz.grad.abs().max().item() == 0.0)
try:
    trainops.cross_entropy(z.clone().requires_grad_(), torch.full((32,), 999))
    check("cross-entropy rejects out-of-range labels", False)
except RuntimeError:
    check("cross-entropy rejects out-of-range labels", True)
small = torch.randn(8, 10, requires_grad=True)
sl = torch.randint(0, 10, (8,))
check("cross-entropy small vocab goes to torch (bit-identical)", torch.equal(trainops.cross_entropy(small, sl), F.cross_entropy(small, sl)))
with torch.no_grad():
    check("no-grad inference uses torch", rel(trainops.gelu(x), F.gelu(x)) < 1e-6)
mod = nn.Sequential(nn.GELU(), nn.SiLU(), nn.AdaptiveAvgPool2d(1))
keep = copy.deepcopy(mod)
check("trainops.patch counts", trainops.patch(mod) == 3)
trainops.unpatch(mod)
check("trainops.unpatch restores", all("forward" not in m.__dict__ for m in mod.modules()) and str(mod) == str(keep))

print("\nfuse_inference (BatchNorm folded into the convolution, ReLU inside the kernel)")
from h618_torch import infer  # noqa: E402


def cbr(i, o, k=3, s=1, g=1):
    return [nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU()]


torch.manual_seed(7)
cnn = nn.Sequential(*cbr(3, 8), *cbr(8, 8, 3, 2, 8), *cbr(8, 16, 1), nn.Conv2d(16, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 4))
for m in cnn.modules():
    if isinstance(m, nn.BatchNorm2d):
        m.running_mean.normal_(0, .3); m.running_var.uniform_(.5, 1.5); m.weight.data.uniform_(.5, 1.5); m.bias.data.normal_(0, .2)
cnn.eval()
ix = torch.randn(3, 3, 17, 15)
keep = copy.deepcopy(cnn.state_dict())
fast = infer.fuse_inference(cnn, example=ix, seconds=0.05)
with torch.no_grad():
    check("fused model equals the original", rel(fast(ix), cnn(ix)) < 1e-5, f"{rel(fast(ix), cnn(ix)):.1e}")
    other = torch.randn(2, 3, 9, 9)
    check("batch of one and a different size", rel(fast(ix[:1]), cnn(ix[:1])) < 1e-5 and rel(fast(other), cnn(other)) < 1e-5)
check("four Conv(+BN)(+ReLU) runs fused", fast.fused_layers == 4, str(fast.fused_layers))
check("the original model is untouched", all(torch.equal(keep[k], v) for k, v in cnn.state_dict().items()) and isinstance(cnn[1], nn.BatchNorm2d))
try:
    infer.fuse_inference(nn.Sequential(*cbr(3, 4)).train())
    check("training-mode model is refused", False)
except ValueError:
    check("training-mode model is refused", True)
check("fused model is deep-copyable", rel(copy.deepcopy(fast)(ix), fast(ix)) < 1e-7)

print("\ntune_training tries the kernels")
from h618_torch import tune_training  # noqa: E402
net = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(16, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 5))
bx, by = torch.randn(8, 3, 32, 32), torch.randint(0, 5, (8,))
before = copy.deepcopy(net.state_dict())
tuned = tune_training(net, lambda m, b: F.cross_entropy(m(b[0]), b[1]), (bx, by), seconds=0.1, rounds=1)
names = [r["name"] for r in tuned.results]
check("kernel options are in the search", any("h618 kernels" in n for n in names), "; ".join(names))
rows = [r for r in tuned.results if r.get("kernels")]
check("kernel options agree with default PyTorch or are skipped", all(r["status"] == "ok" or r["status"].startswith("skipped") for r in rows),
      "; ".join(r["status"] for r in rows))
check("the search left the model untouched", all(torch.equal(before[k], v) for k, v in net.state_dict().items()) and not hasattr(net[0], "_h618_orig"))
tuned.prepare(net)
check("prepare() patches only if the kernels were chosen", hasattr(net[0], "_h618_orig") == tuned.kernels)
conv.unpatch(net)
nnops.unpatch(net)
trainops.unpatch(net)
tuned2 = tune_training(net, lambda m, b: F.cross_entropy(m(b[0]), b[1]), (bx, by), seconds=0.05, rounds=1, kernels=False)
check("kernels=False leaves them out", not any("h618 kernels" in r["name"] for r in tuned2.results))

print(f"\n{_checks - _fail}/{_checks} passed")
sys.exit(1 if _fail else 0)
