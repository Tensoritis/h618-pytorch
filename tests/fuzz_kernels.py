#!/usr/bin/env python3
"""Randomized comparison of the NEON kernels with torch: random shapes, strides, paddings, odd sizes,
non-contiguous inputs. Prints every mismatch with the exact configuration.

    python tests/fuzz_kernels.py [cases=400] [seed=0]
"""
import os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
import torch.nn as nn
import torch.nn.functional as F
from h618_torch import conv, nnops, trainops

torch.set_num_threads(4)
cases = int(sys.argv[1]) if len(sys.argv) > 1 else 400
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = random.Random(seed); torch.manual_seed(seed)
bad = 0; total = 0; used = {"conv": 0, "dw": 0}

def rel(a, b): return ((a - b).abs().max() / max(1.0, b.abs().max())).item()
def report(kind, cfg, err):
    global bad
    bad += 1
    print(f"MISMATCH {kind} {cfg} err {err}", flush=True)

def run_grads(fn, ps, dy):
    ps = [p.detach().clone().requires_grad_(True) for p in ps]
    out = fn(*ps); out.backward(dy)
    return out.detach(), [p.grad for p in ps]

for i in range(cases):
    total += 1
    kind = rng.choice(["conv", "conv", "dw", "bn", "pool", "act", "ce", "gap"])
    try:
        if kind in ("conv", "dw"):
            N = rng.randint(1, 3); H = rng.randint(3, 34); W = rng.randint(3, 34)
            k = rng.choice([1, 3, 3, 3, 5, 7]); s = rng.choice([1, 1, 2, 3]); p = rng.randint(0, k // 2 + 1)
            if H + 2 * p < k or W + 2 * p < k: continue
            if kind == "dw":
                C = rng.randint(1, 20); ci = co = C; g = C
            else:
                ci = rng.randint(1, 40); co = rng.randint(1, 40); g = 1
            bias = rng.random() < 0.7
            x = torch.randn(N, ci, H, W); w = torch.randn(co, ci // g, k, k) * 0.3; b = torch.randn(co) if bias else None
            if rng.random() < 0.25:                      # non-contiguous input
                x = torch.randn(N, H, W, ci).permute(0, 3, 1, 2)
            ref = F.conv2d(x, w, b, s, p, 1, g); dy = torch.randn_like(ref)
            ps = [x, w] + ([b] if bias else [])
            f = (lambda x, w, b=None: conv.conv2d(x, w, b, s, p, 1, g)); r = (lambda x, w, b=None: F.conv2d(x, w, b, s, p, 1, g))
            o1, g1 = run_grads(f, ps, dy); o2, g2 = run_grads(r, ps, dy)
            e = max([rel(o1, o2)] + [rel(a, c) for a, c in zip(g1, g2)])
            if conv.eligible(x, w, (s, s), (p, p), (1, 1), g): used[kind] += 1
            if e > 5e-4: report(kind, dict(N=N, ci=ci, co=co, H=H, W=W, k=k, s=s, p=p, g=g, bias=bias, contiguous=x.is_contiguous()), e)
        elif kind == "bn":
            N = rng.randint(1, 5); C = rng.randint(1, 24); H = rng.randint(1, 20); W = rng.randint(1, 20); relu = rng.random() < 0.5
            if N * H * W < 2: continue
            m1 = nn.BatchNorm2d(C); m2 = nn.BatchNorm2d(C)
            gw, gb = torch.rand(C) + .5, torch.randn(C)          # one draw, shared by both modules
            with torch.no_grad():
                for m in (m1, m2): m.weight.copy_(gw); m.bias.copy_(gb)
            seq1 = nn.Sequential(m1, nn.ReLU()) if relu else nn.Sequential(m1); seq2 = nn.Sequential(m2, nn.ReLU()) if relu else nn.Sequential(m2)
            nnops.patch(seq1)
            x = torch.randn(N, C, H, W) * 2 + 1; dy = torch.randn(N, C, H, W)
            xa = x.clone().requires_grad_(); xb = x.clone().requires_grad_()
            ya = seq1(xa); yb = seq2(xb); ya.backward(dy); yb.backward(dy)
            e = max(rel(ya, yb), rel(xa.grad, xb.grad), rel(m1.weight.grad, m2.weight.grad), rel(m1.bias.grad, m2.bias.grad),
                    rel(m1.running_mean, m2.running_mean), rel(m1.running_var, m2.running_var))
            if e > 5e-4: report("bn", dict(N=N, C=C, H=H, W=W, relu=relu), e)
        elif kind == "pool":
            N = rng.randint(1, 3); C = rng.randint(1, 6); H = rng.randint(2, 30); W = rng.randint(2, 30)
            x = torch.randn(N, C, H, W).round() if rng.random() < 0.5 else torch.randn(N, C, H, W)   # rounding makes ties
            mp = nn.Sequential(nn.MaxPool2d(2)); nnops.patch(mp)
            xa = x.clone().requires_grad_(); xb = x.clone().requires_grad_()
            ya = mp(xa); yb = F.max_pool2d(xb, 2); dy = torch.randn_like(yb); ya.backward(dy); yb.backward(dy)
            e = max(rel(ya, yb), rel(xa.grad, xb.grad))
            if e > 1e-6: report("pool", dict(N=N, C=C, H=H, W=W), e)
        elif kind == "act":
            n = rng.choice([1, 3, 4, 5, 17, 1023, 1024, 1025, 5000]); x = torch.randn(n) * rng.choice([0.1, 1, 5, 20]); dy = torch.randn(n)
            for name, f, r in (("gelu", trainops.gelu, F.gelu), ("gelu-tanh", lambda t: trainops.gelu(t, "tanh"), lambda t: F.gelu(t, approximate="tanh")), ("silu", trainops.silu, F.silu)):
                o1, g1 = run_grads(f, [x], dy); o2, g2 = run_grads(r, [x], dy)
                e = max(rel(o1, o2), rel(g1[0], g2[0]))
                if e > 2e-5: report(name, dict(n=n), e)
        elif kind == "ce":
            B = rng.randint(1, 40); V = rng.choice([64, 65, 67, 100, 257, 1000, 4096]); z = torch.randn(B, V) * rng.choice([1, 5, 20])
            lab = torch.randint(0, V, (B,)); ig = rng.random() < 0.4
            if ig: lab[torch.rand(B) < 0.3] = -100
            if (lab != -100).sum() == 0: continue
            o1, g1 = run_grads(lambda t: trainops.cross_entropy(t, lab), [z], torch.tensor(1.0)); o2, g2 = run_grads(lambda t: F.cross_entropy(t, lab), [z], torch.tensor(1.0))
            e = max(rel(o1, o2), rel(g1[0], g2[0]))
            if e > 1e-5: report("ce", dict(B=B, V=V, ignored=ig), e)
        else:
            N = rng.randint(1, 4); C = rng.randint(1, 20); H = rng.randint(1, 15); W = rng.randint(1, 15); x = torch.randn(N, C, H, W); dy = torch.randn(N, C, 1, 1)
            o1, g1 = run_grads(trainops.global_avg_pool, [x], dy); o2, g2 = run_grads(lambda t: F.adaptive_avg_pool2d(t, 1), [x], dy)
            e = max(rel(o1, o2), rel(g1[0], g2[0]))
            if e > 1e-5: report("gap", dict(N=N, C=C, H=H, W=W), e)
    except Exception as ex:  # noqa: BLE001
        report(kind, "raised", f"{type(ex).__name__}: {ex}")
print(f"{total - bad}/{total} cases clean (seed {seed}); native path used for {used['conv']} dense and {used['dw']} depthwise convolutions")
sys.exit(1 if bad else 0)
