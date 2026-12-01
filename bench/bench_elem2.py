"""h618_torch.elem2 vs torch, op by op. >1x means ours is faster."""
import os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import elem2
torch.set_num_threads(4); torch.manual_seed(0)
def med(f, n=9):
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
    to, tr = med(fo), med(fr); rows.append((key, tr / to)); print(f"{name:36s} torch {tr:8.2f} ms | ours {to:8.2f} ms | {tr/to:5.2f}x", flush=True)
x = torch.randn(1024, 1024); y = torch.randn(1024, 1024); pos = x.abs() + .1; m = torch.rand(1024, 1024) > .5
case("exp 1M fwd+bwd", "exp", elem2.exp, torch.exp, x, grad=True)
case("log 1M fwd+bwd", "log", elem2.log, torch.log, pos, grad=True)
case("sqrt 1M fwd+bwd", "sqrt", elem2.sqrt, torch.sqrt, pos, grad=True)
case("rand 1M", "rand", lambda: elem2.rand(1 << 20), lambda: torch.rand(1 << 20))
case("randn 1M", "randn", lambda: elem2.randn(1 << 20), lambda: torch.randn(1 << 20))
case("bernoulli 1M", "bernoulli", lambda: elem2.bernoulli((1 << 20,), .5), lambda: torch.empty(1 << 20).bernoulli_(.5))
case("transpose 1024x1024", "transpose", elem2.transpose_contiguous, lambda t: t.t().contiguous(), x)
case("transpose 8x(256x512)", "transpose", elem2.transpose_contiguous, lambda t: t.transpose(-1, -2).contiguous(), torch.randn(8, 256, 512))
img = torch.randn(8, 32, 32, 32)
case("pixel_shuffle 2 fwd+bwd", "pixel_shuffle", lambda t: elem2.pixel_shuffle(t, 2), lambda t: F.pixel_shuffle(t, 2), img, grad=True)
case("pixel_unshuffle 2", "pixel_unshuffle", lambda t: elem2.pixel_unshuffle(t, 2), lambda t: F.pixel_unshuffle(t, 2), torch.randn(8, 8, 64, 64))
img = torch.randn(8, 32, 64, 64)
case("avg_pool 3x3 s1 p1 fwd+bwd", "avg_pool3", elem2.avg_pool3_same, lambda t: F.avg_pool2d(t, 3, 1, 1), img, grad=True)
case("swiglu 1024x1024 fwd+bwd", "swiglu", elem2.swiglu, lambda a, b: F.silu(a) * b, x, y, grad=True)
w = torch.randn(1024)
case("rms_norm 1024x1024 fwd+bwd", "rms_norm", elem2.rms_norm, lambda a, w: a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-6) * w, x, w, grad=True)
case("masked_fill 1M", "masked_fill", lambda t: elem2.masked_fill(t, m, -1e9), lambda t: t.masked_fill(m, -1e9), x)
case("masked_fill bcast row", "masked_fill", lambda t: elem2.masked_fill(t, m[0:1], -1e9), lambda t: t.masked_fill(m[0:1], -1e9), x)
case("cosine_similarity 1024x1024", "cosine", elem2.cosine_similarity, F.cosine_similarity, x, y, grad=True)
case("sort rows 1024x1024", "sort", lambda t: elem2.sort(t), lambda t: torch.sort(t), x)
case("sort rows desc 4096x64", "sort", lambda t: elem2.sort(t, -1, True), lambda t: torch.sort(t, -1, True), torch.randn(4096, 64))
idx = torch.randint(0, 1024, (1024, 1024))
case("gather last 1024x1024 fwd+bwd", "gather", lambda s: elem2.gather(s, -1, idx), lambda s: s.gather(-1, idx), x, grad=True)
small = torch.randint(0, 1000, (1024, 8))
case("gather last k=8", "gather", lambda s: elem2.gather(s, -1, small), lambda s: s.gather(-1, small), torch.randn(1024, 1000))
img = torch.randn(8, 32, 64, 64)
case("resize bilinear 64->96 fwd+bwd", "resize_bilinear", lambda t: elem2.resize_bilinear(t, 96), lambda t: F.interpolate(t, size=96, mode="bilinear"), img, grad=True)
case("resize bilinear 64->40", "resize_bilinear", lambda t: elem2.resize_bilinear(t, 40), lambda t: F.interpolate(t, size=40, mode="bilinear"), img)
best = {}
for k, v in rows: best.setdefault(k, []).append(v)
print("\nSUMMARY")
for k, v in best.items(): print(f"  {k:16s} {min(v):5.2f}x .. {max(v):5.2f}x  {'KEEP' if min(v) > 1.05 else ('mixed' if max(v) > 1.05 else 'torch wins')}")
