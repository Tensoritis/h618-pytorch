import os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import elem3
torch.set_num_threads(4); torch.manual_seed(0)
def med(f, n=7):
    for _ in range(2): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2] * 1000
rows = []
def case(name, key, ours, ref, *a, grad=False):
    if grad:
        def wrap(fn):
            def run():
                xs = [t.detach().clone().requires_grad_() for t in a]; fn(*xs).sum().backward()
            return run
        fo, fr = wrap(ours), wrap(ref)
    else: fo, fr = (lambda: ours(*a)), (lambda: ref(*a))
    to, tr = med(fo), med(fr); rows.append((key, tr / to)); print(f"{name:40s} torch {tr:8.2f} ms | ours {to:8.2f} ms | {tr/to:5.2f}x", flush=True)
x1 = torch.randn(1 << 20); img = torch.randn(8, 32, 64, 64)
def sig_chain(f): return lambda t: f(t) * 2        # a real consumer instead of an expanded-ones gradient
case("sigmoid 1M fwd+bwd", "sigmoid", lambda t: elem3.sigmoid(t) * 2, lambda t: torch.sigmoid(t) * 2, x1, grad=True)
case("tanh 1M fwd+bwd", "tanh", lambda t: elem3.tanh(t) * 2, lambda t: torch.tanh(t) * 2, x1, grad=True)
case("bicubic 2x 8x32x64x64 fwd", "bicubic", lambda t: elem3.resize_bicubic(t, 128), lambda t: F.interpolate(t, size=128, mode="bicubic"), img)
case("bicubic 2x fwd+bwd", "bicubic", lambda t: elem3.resize_bicubic(t, 128), lambda t: F.interpolate(t, size=128, mode="bicubic"), img, grad=True)
case("bicubic 64->40 fwd", "bicubic", lambda t: elem3.resize_bicubic(t, 40), lambda t: F.interpolate(t, size=40, mode="bicubic"), img)
case("pad 2 const fwd+bwd", "pad2d", lambda t: elem3.pad2d(t, (2, 2, 2, 2)), lambda t: F.pad(t, (2, 2, 2, 2)), img, grad=True)
case("adaptive_avg 7x7 fwd+bwd", "adaptive_avg_pool", lambda t: elem3.adaptive_avg_pool2d(t, 7), lambda t: F.adaptive_avg_pool2d(t, 7), img, grad=True)
case("adaptive_avg 3x5 fwd", "adaptive_avg_pool", lambda t: elem3.adaptive_avg_pool2d(t, (3, 5)), lambda t: F.adaptive_avg_pool2d(t, (3, 5)), img)
case("instance_norm fwd", "instance_norm", lambda t: elem3.instance_norm(t), lambda t: F.instance_norm(t), img)
case("instance_norm fwd+bwd", "instance_norm", lambda t: elem3.instance_norm(t), lambda t: F.instance_norm(t), img, grad=True)
best = {}
for k, v in rows: best.setdefault(k, []).append(v)
print("\nSUMMARY")
for k, v in best.items(): print(f"  {k:18s} {min(v):5.2f}x .. {max(v):5.2f}x  {'KEEP' if min(v) > 1.05 else ('mixed' if max(v) > 1.05 else 'torch wins')}")
