import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
torch.set_num_threads(4); torch.manual_seed(0)
def med(f, n=5):
    for _ in range(2): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
def out(n, *kv): print(f"{n:46s} " + " | ".join(f"{k} {v:8.2f}" for k, v in kv), flush=True)
img = torch.randn(8, 32, 64, 64)
out("instance_norm vs group_norm(C groups) fwd", ("instance", med(lambda: F.instance_norm(img))), ("group(C)", med(lambda: F.group_norm(img, 32))))
def fb(f):
    def r(): f(img.clone().requires_grad_()).sum().backward()
    return r
out("instance_norm vs group_norm(C) fwd+bwd", ("instance", med(fb(F.instance_norm))), ("group(C)", med(fb(lambda t: F.group_norm(t, 32)))))
print("== linear fwd+bwd variants (512x1024x1024)")
x = torch.randn(512, 1024); w = torch.randn(1024, 1024, requires_grad=True); b = torch.randn(1024, requires_grad=True)
def lin(x_): return F.linear(x_, w, b)
r = {}
for od in (True, False):
    torch.backends.mkldnn.enabled = od
    r["onednn" if od else "native"] = med(lambda: lin(x.clone().requires_grad_()).sum().backward())
torch.backends.mkldnn.enabled = True
def manual():
    xx = x.clone(); y = xx @ w.t() + b; g = torch.ones_like(y); gx = g @ w; gw = g.t() @ xx; gb = g.sum(0)
r["manual 3 matmuls"] = med(manual)
out("linear", *r.items())
for (m, k, n) in [(64, 512, 512), (4096, 256, 256), (32, 4096, 1024)]:
    xx = torch.randn(m, k); ww = torch.randn(n, k, requires_grad=True); r = {}
    for od in (True, False):
        torch.backends.mkldnn.enabled = od
        r["onednn" if od else "native"] = med(lambda: F.linear(xx.clone().requires_grad_(), ww).sum().backward())
    torch.backends.mkldnn.enabled = True; out(f"linear {m}x{k}x{n} fwd+bwd", *r.items())
print("== sigmoid family by thread count (fwd only, 1M)")
from h618_torch import elem
x1 = torch.randn(1 << 20)
for nm, fn, ref in [("sigmoid", elem.sigmoid, torch.sigmoid), ("tanh", elem.tanh, torch.tanh), ("leaky", lambda t: elem.leaky_relu(t, .1), lambda t: F.leaky_relu(t, .1)), ("hardswish", elem.hardswish, F.hardswish)]:
    rr = {"torch": med(lambda: ref(x1))}
    for nt in (1, 2, 4):
        elem.NTHREADS = nt; rr[f"ours{nt}"] = med(lambda: fn(x1))
    elem.NTHREADS = 4; out(nm + " fwd 1M", *rr.items())
xg = torch.randn(1 << 20, requires_grad=True)
for nm, fn, ref in [("sigmoid", elem.sigmoid, torch.sigmoid), ("leaky", lambda t: elem.leaky_relu(t, .1), lambda t: F.leaky_relu(t, .1))]:
    rr = {"torch": med(lambda: ref(xg).sum().backward()), "ours": med(lambda: fn(xg).sum().backward())}
    out(nm + " fwd+bwd 1M (incl. sum)", *rr.items())
print("== bicubic / pad / adaptive / topk sorts")
out("bicubic 2x fwd", ("torch", med(lambda: F.interpolate(img, scale_factor=2, mode="bicubic"))))
out("topk k=5 vs sort[:, :5] (1024x1024)", ("topk", med(lambda: torch.randn(1)+0 if False else x.topk(5, -1))), ("sort", med(lambda: x.sort(-1, descending=True))))
