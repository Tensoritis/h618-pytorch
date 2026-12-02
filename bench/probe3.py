"""Probe 3: where is there still headroom? Each line: torch default vs the best alternative we could build from."""
import time, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4); torch.manual_seed(0)
def med(f, n=5):
    for _ in range(2): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
def out(n, *kv): print(f"{n:46s} " + " | ".join(f"{k} {v:8.2f}" for k, v in kv), flush=True)
def fb(fn, *a):
    def r():
        xs = [t.detach().clone().requires_grad_() for t in a]; fn(*xs).sum().backward()
    return r
def conv_case(name, mod_args, x_shape, groups=1):
    m = nn.Conv2d(*mod_args[:3], **mod_args[3]); x = torch.randn(*x_shape)
    res = {}
    for od in (True, False):
        torch.backends.mkldnn.enabled = od
        res["onednn" if od else "native"] = med(lambda: m(x.clone().requires_grad_()).sum().backward())
    torch.backends.mkldnn.enabled = True
    out(name + " fwd+bwd", *res.items())
print("== convolutions (fwd+bwd, oneDNN on vs off)")
conv_case("dense 5x5 c32->32 64x64 b4", (32, 32, 5, dict(padding=2)), (4, 32, 64, 64))
conv_case("dense 7x7 c3->32 s2 112x112 b2", (3, 32, 7, dict(padding=3, stride=2)), (2, 3, 112, 112))
conv_case("dw 5x5 c64 56x56 b4", (64, 64, 5, dict(padding=2, groups=64)), (4, 64, 56, 56))
conv_case("dw 7x7 c64 56x56 b4", (64, 64, 7, dict(padding=3, groups=64)), (4, 64, 56, 56))
conv_case("dw 3x3 s2 c64 56x56 b4", (64, 64, 3, dict(padding=1, stride=2, groups=64)), (4, 64, 56, 56))
conv_case("dense 3x3 s2 c32->64 64x64 b4", (32, 64, 3, dict(padding=1, stride=2)), (4, 32, 64, 64))
conv_case("dense 3x3 dilated 2 c32 32x32 b4", (32, 32, 3, dict(padding=2, dilation=2)), (4, 32, 32, 32))
conv_case("grouped 3x3 g4 c64 32x32 b4", (64, 64, 3, dict(padding=1, groups=4)), (4, 64, 32, 32))
conv_case("1x1 c64->128 32x32 b8", (64, 128, 1, {}), (8, 64, 32, 32))
conv_case("dense 3x3 c256->256 K>1152 14x14 b4", (256, 256, 3, dict(padding=1)), (4, 256, 14, 14))
x = torch.randn(8, 64, 32, 32); w1 = torch.randn(128, 64, 1, 1)
def mm1x1(x, w):
    B, C, H, W = x.shape; return (w.view(w.shape[0], C) @ x.reshape(B, C, H * W)).view(B, -1, H, W)
out("1x1 as batched matmul (fwd+bwd)", ("mm", med(fb(mm1x1, x, w1))), ("conv", med(fb(lambda a, b: F.conv2d(a, b), x, w1))))
print("== transposed convolutions")
for (k, s, p) in [(4, 2, 1), (3, 2, 1), (2, 2, 0)]:
    ct = nn.ConvTranspose2d(32, 16, k, s, p); xx = torch.randn(4, 32, 32, 32)
    r = {}
    for od in (True, False):
        torch.backends.mkldnn.enabled = od; r["onednn" if od else "native"] = med(lambda: ct(xx.clone().requires_grad_()).sum().backward())
    torch.backends.mkldnn.enabled = True; out(f"convT k{k} s{s} p{p} fwd+bwd", *r.items())
print("== norms (fwd+bwd)")
a = torch.randn(1024, 1024); ln = nn.LayerNorm(1024)
out("layer_norm 1024x1024", ("torch", med(lambda: ln(a.clone().requires_grad_()).sum().backward())))
img = torch.randn(8, 32, 64, 64); gn = nn.GroupNorm(8, 32); inn = nn.InstanceNorm2d(32, affine=True)
out("group_norm 8x32x64x64", ("torch", med(lambda: gn(img.clone().requires_grad_()).sum().backward())))
out("instance_norm 8x32x64x64", ("torch", med(lambda: inn(img.clone().requires_grad_()).sum().backward())))
print("== misc ops")
b = torch.randn(1024, 1024)
out("topk k=5 / k=50", ("k5", med(lambda: b.topk(5, -1))), ("k50", med(lambda: b.topk(50, -1))))
out("argmax / argmin last", ("argmax", med(lambda: b.argmax(-1))), ("argmin", med(lambda: b.argmin(-1))))
out("cumsum / cumprod last", ("cumsum", med(lambda: b.cumsum(-1))), ("cumprod", med(lambda: b.cumprod(-1))))
out("flip / roll / repeat(2,2)", ("flip", med(lambda: b.flip(-1))), ("roll", med(lambda: b.roll(7, -1))), ("repeat", med(lambda: b.repeat(2, 2))))
idx = torch.randint(0, 1024, (4096,)); v = torch.randn(4096, 1024)
out("index_put_ accumulate / scatter_add dim0", ("index_add", med(lambda: torch.zeros(1024, 1024).index_add_(0, idx, v))), ("scatter_add", med(lambda: torch.zeros(1024, 1024).scatter_add_(0, idx.unsqueeze(1).expand(-1, 1024), v))))
out("pad const / pad reflect (img)", ("const", med(lambda: F.pad(img, (2, 2, 2, 2)))), ("reflect", med(lambda: F.pad(img, (2, 2, 2, 2), mode="reflect"))))
out("adaptive_avg 7x7 / 3x5 fwd+bwd", ("7x7", med(fb(lambda t: F.adaptive_avg_pool2d(t, 7), img))), ("3x5", med(fb(lambda t: F.adaptive_avg_pool2d(t, (3, 5)), img))))
out("nll_loss 4096x1000", ("nll", med(lambda: F.nll_loss(torch.randn(4096, 1000, requires_grad=True).log_softmax(-1), torch.randint(0, 1000, (4096,))).backward())))
out("interp nearest 1.5x / bicubic 2x", ("nearest1.5", med(lambda: F.interpolate(img, scale_factor=1.5))), ("bicubic", med(lambda: F.interpolate(img, scale_factor=2, mode="bicubic"))))
out("sum dim0 / mean dim1 (4096x256)", ("sum0", med(lambda: v[:, :256].sum(0))), ("mean1", med(lambda: v[:, :256].mean(1))))
print("== matmul")
for (m, k, n) in [(512, 1024, 1024), (64, 512, 512), (4096, 256, 256), (1, 4096, 4096)]:
    A, B = torch.randn(m, k), torch.randn(k, n); t = med(lambda: A @ B); out(f"matmul {m}x{k}x{n}", ("ms", t), ("GFLOP/s", 2 * m * k * n / t / 1e6))
bA, bB = torch.randn(8, 128, 64), torch.randn(8, 64, 128)
out("bmm 8x128x64x128 / loop of mm", ("bmm", med(lambda: torch.bmm(bA, bB))), ("loop", med(lambda: [bA[i] @ bB[i] for i in range(8)])))
lin = nn.Linear(1024, 1024); xl = torch.randn(512, 1024)
out("linear fwd+bwd 512x1024x1024", ("torch", med(lambda: lin(xl.clone().requires_grad_()).sum().backward())))
print("== sigmoid family by thread count (fwd only, 1M)")
from h618_torch import elem
import ctypes
x1 = torch.randn(1 << 20)
for nm, fn, ref in [("sigmoid", elem.sigmoid, torch.sigmoid), ("tanh", elem.tanh, torch.tanh), ("leaky", lambda t: elem.leaky_relu(t, .1), lambda t: F.leaky_relu(t, .1)), ("hardswish", elem.hardswish, F.hardswish)]:
    r = {"torch": med(lambda: ref(x1))}
    for nt in (1, 2, 4):
        elem.NTHREADS = nt; r[f"ours{nt}"] = med(lambda: fn(x1))
    elem.NTHREADS = 4; out(nm + " fwd 1M", *r.items())
