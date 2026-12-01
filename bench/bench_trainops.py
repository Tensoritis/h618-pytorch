"""Correctness (vs torch autograd) and speed of the NEON training kernels. Needs csrc/build.sh first."""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import trainops as T
torch.set_num_threads(4); torch.manual_seed(0)
print("native kernels available:", T.available())
def med(f, n=9):
    for _ in range(2): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
def case(name, mine, ref, params, dy=None):
    """mine/ref: callables taking tensors list -> output; compare outputs and grads, then time fwd+bwd."""
    def run(fn):
        ps = [p.detach().clone().requires_grad_(p.requires_grad) for p in params]
        out = fn(*ps); g = dy if dy is not None else torch.ones_like(out)
        out.backward(g); return out.detach(), [p.grad for p in ps if p.grad is not None], ps
    o1, g1, _ = run(mine); o2, g2, _ = run(ref)
    e = max([(o1 - o2).abs().max().item()] + [((a - b).abs().max() / max(1.0, b.abs().max())).item() for a, b in zip(g1, g2)])
    def timeit(fn):
        ps = [p.detach().clone().requires_grad_(p.requires_grad) for p in params]
        def f():
            for p in ps: p.grad = None
            out = fn(*ps); out.backward(dy if dy is not None else torch.ones_like(out))
        return med(f)
    a = timeit(ref); b = timeit(mine)
    print(f"{name:42s} torch {a:8.2f} ms  h618 {b:8.2f} ms  ({a/b:4.2f}x)  err {e:.1e}  {'ok' if e < 1e-3 else 'MISMATCH'}", flush=True)
for (R, D) in [(512, 768), (2048, 256), (128, 1024), (4096, 64)]:
    x = torch.randn(R, D, requires_grad=True); w = torch.rand(D, requires_grad=True) + .5; b = torch.randn(D, requires_grad=True)
    case(f"layernorm R{R} D{D}", lambda x, w, b: T.layer_norm(x, w, b), lambda x, w, b: F.layer_norm(x, (D,), w, b), [x, w, b], torch.randn(R, D))
for (B, V) in [(64, 1000), (256, 10), (16, 32000), (512, 100)]:
    z = torch.randn(B, V, requires_grad=True); lab = torch.randint(0, V, (B,))
    case(f"cross-entropy B{B} V{V}", lambda z: T.cross_entropy(z, lab), lambda z: F.cross_entropy(z, lab), [z], torch.tensor(1.0))
for n in (1 << 18, 1 << 20):
    x = torch.randn(n, requires_grad=True); dy = torch.randn(n)
    case(f"gelu(erf) n={n}", lambda x: T.gelu(x), lambda x: F.gelu(x), [x], dy)
    case(f"gelu(tanh) n={n}", lambda x: T.gelu(x, "tanh"), lambda x: F.gelu(x, approximate="tanh"), [x], dy)
    case(f"silu n={n}", lambda x: T.silu(x), lambda x: F.silu(x), [x], dy)
for (N, C, H) in [(8, 256, 14), (16, 512, 7), (8, 64, 56)]:
    x = torch.randn(N, C, H, H, requires_grad=True); dy = torch.randn(N, C, 1, 1)
    case(f"global avg pool N{N} C{C} {H}x{H}", lambda x: T.global_avg_pool(x), lambda x: F.adaptive_avg_pool2d(x, 1), [x], dy)
