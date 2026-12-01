"""h618_torch.elem vs torch, op by op (forward+backward where autograd applies). Prints speedup; >1 means ours is faster."""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import elem
torch.set_num_threads(4); torch.manual_seed(0)

def med(f, n=9):
    for _ in range(2): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2] * 1000

def fb(fn, *a):
    def run():
        xs = [t.detach().clone().requires_grad_() if t.is_floating_point() and getattr(t, "_g", True) else t for t in a]
        out = fn(*xs); (out.sum() if out.dim() else out).backward()
    return run

rows = []
def case(name, key, ours, ref, *a, grad=True):
    if grad: fo, fr = fb(ours, *a), fb(ref, *a)
    else: fo, fr = (lambda: ours(*a)), (lambda: ref(*a))
    to, tr = med(fo), med(fr)
    rows.append((name, key, tr, to)); print(f"{name:34s} torch {tr:8.2f} ms | ours {to:8.2f} ms | {tr/to:5.2f}x", flush=True)

x1 = torch.randn(512 * 1024)
for nm, fo, fr in [("sigmoid", elem.sigmoid, torch.sigmoid), ("tanh", elem.tanh, torch.tanh), ("leaky_relu", lambda x: elem.leaky_relu(x, .1), lambda x: F.leaky_relu(x, .1)),
                   ("elu", elem.elu, F.elu), ("hardswish", elem.hardswish, F.hardswish), ("mish", elem.mish, F.mish), ("softplus", elem.softplus, F.softplus)]:
    case(nm + " 512K fwd+bwd", nm, fo, fr, x1)
case("softmax 4096x256", "softmax", elem.softmax, lambda x: F.softmax(x, -1), torch.randn(4096, 256))
case("softmax attn 8x64x64 x16", "softmax", elem.softmax, lambda x: F.softmax(x, -1), torch.randn(16, 8, 64, 64))
case("log_softmax 1024x1000", "log_softmax", elem.log_softmax, lambda x: F.log_softmax(x, -1), torch.randn(1024, 1000))
case("dropout 1M fwd+bwd", "dropout", lambda x: elem.dropout(x, .5), lambda x: F.dropout(x, .5), torch.randn(1 << 20))
case("dropout 64x512 fwd+bwd", "dropout", lambda x: elem.dropout(x, .1), lambda x: F.dropout(x, .1), torch.randn(64, 512))
xb, tb = torch.randn(1 << 19), torch.rand(1 << 19)
case("mse_loss 512K", "mse_loss", lambda x: elem.mse_loss(x, tb), lambda x: F.mse_loss(x, tb), xb)
case("l1_loss 512K", "l1_loss", lambda x: elem.l1_loss(x, tb), lambda x: F.l1_loss(x, tb), xb)
case("smooth_l1_loss 512K", "smooth_l1_loss", lambda x: elem.smooth_l1_loss(x, tb), lambda x: F.smooth_l1_loss(x, tb), xb)
case("bce_with_logits 512K", "bce_with_logits", lambda x: elem.bce_with_logits(x, tb), lambda x: F.binary_cross_entropy_with_logits(x, tb), xb)
xp = torch.randn(8, 32, 64, 64)
case("avg_pool2 8x32x64x64", "avg_pool2", elem.avg_pool2, lambda x: F.avg_pool2d(x, 2), xp)
case("max_pool k3 s2 p1 8x32x64x64", "max_pool", lambda x: elem.max_pool(x, 3, 2, 1), lambda x: F.max_pool2d(x, 3, 2, 1), xp)
xu = torch.randn(4, 32, 32, 32)
case("upsample nearest x2 4x32x32x32", "upsample_nearest2", elem.upsample_nearest2, lambda x: F.interpolate(x, scale_factor=2), xu)
case("upsample bilinear x2 4x32x32x32", "upsample_bilinear2", elem.upsample_bilinear2, lambda x: F.interpolate(x, scale_factor=2, mode="bilinear"), xu)
img = torch.randint(0, 256, (16, 3, 128, 128), dtype=torch.uint8); m, s = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
mt, st = torch.tensor(m).view(1, 3, 1, 1), torch.tensor(s).view(1, 3, 1, 1)
case("u8 normalize NCHW 16x3x128x128", "u8_normalize", lambda: elem.normalize_u8(img, m, s), lambda: (img.float() / 255 - mt) / st, grad=False)
hwc = img.permute(0, 2, 3, 1).contiguous()
case("u8 NHWC->NCHW normalize", "u8_normalize", lambda: elem.normalize_u8(hwc, m, s, nhwc=True), lambda: (hwc.permute(0, 3, 1, 2).float() / 255 - mt) / st, grad=False)
bn_o, bn_r = nn.BatchNorm1d(256), nn.BatchNorm1d(256); elem.patch(nn.Sequential(bn_o))
xbn = torch.randn(4096, 256)
def bn_run(bn):
    def r():
        x = xbn.clone().requires_grad_(); bn(x).sum().backward()
    return r
to, tr = med(bn_run(bn_o)), med(bn_run(bn_r)); rows.append(("batch_norm1d 4096x256", "batch_norm1d", tr, to)); print(f"{'batch_norm1d 4096x256 fwd+bwd':34s} torch {tr:8.2f} ms | ours {to:8.2f} ms | {tr/to:5.2f}x", flush=True)
case("var(-1) 4096x512", "var", elem.var, lambda x: x.var(-1), torch.randn(4096, 512))
w = torch.randn(30000, 128); ids = torch.randint(0, 30000, (32, 128))
case("embedding 30000x128, 4096 ids", "embedding", lambda w: elem.embedding(ids, w), lambda w: F.embedding(ids, w), w)
ct = nn.ConvTranspose2d(32, 16, 2, 2); xc = torch.randn(2, 32, 32, 32)
case("conv_transpose 2x2 s2 2x32x32x32", "conv_transpose2x2", lambda x: elem.conv_transpose2x2(x, ct.weight, ct.bias), lambda x: ct(x), xc)

def opt_bench(name, mk_o, mk_r):
    res = []
    for mk in (mk_o, mk_r):
        torch.manual_seed(1); mod = nn.Sequential(nn.Linear(512, 1024), nn.Linear(1024, 512)); o = mk(mod.parameters())
        for p in mod.parameters(): p.grad = torch.randn_like(p)
        res.append(med(o.step))
    rows.append((name, name, res[1], res[0])); print(f"{name:34s} torch {res[1]:8.2f} ms | ours {res[0]:8.2f} ms | {res[1]/res[0]:5.2f}x", flush=True)
opt_bench("AdamW step 1M params", lambda p: elem.AdamW(p, lr=1e-3), lambda p: torch.optim.AdamW(p, lr=1e-3))
opt_bench("SGD momentum step 1M params", lambda p: elem.SGD(p, lr=1e-2, momentum=.9), lambda p: torch.optim.SGD(p, lr=1e-2, momentum=.9))
def clip(fn):
    def mk():
        ps = [nn.Parameter(torch.zeros(1 << 19)) for _ in range(4)]
        for p in ps: p.grad = torch.randn(1 << 19) * 5
        return ps
    ps = mk(); return lambda: fn(ps, 1.0)
to, tr = med(clip(elem.clip_grad_norm_)), med(clip(nn.utils.clip_grad_norm_))
rows.append(("clip_grad_norm_", "clip_grad_norm_", tr, to)); print(f"{'clip_grad_norm_ 2M params':34s} torch {tr:8.2f} ms | ours {to:8.2f} ms | {tr/to:5.2f}x", flush=True)

print("\nSUMMARY (>1.05x kept)")
best = {}
for n, k, tr, to in rows: best.setdefault(k, []).append(tr / to)
for k, v in best.items(): print(f"  {k:20s} {min(v):5.2f}x .. {max(v):5.2f}x   {'KEEP' if min(v) > 1.05 else ('mixed' if max(v) > 1.05 else 'torch wins')}")
