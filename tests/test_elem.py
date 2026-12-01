"""Correctness of h618_torch.elem against torch (forward values and gradients)."""
import copy, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn as nn, torch.nn.functional as F
from h618_torch import elem

torch.manual_seed(0)
fails = 0; checks = 0
def close(name, a, b, rtol=2e-4, atol=2e-5):
    global fails, checks
    checks += 1
    if not torch.allclose(a, b, rtol=rtol, atol=atol):
        fails += 1; print("FAIL", name, float((a - b).abs().max()))

def grad_pair(f_ours, f_ref, *shape, name, scale=3.0, **kw):
    x = (torch.randn(*shape) * scale).requires_grad_()
    x2 = x.detach().clone().requires_grad_()
    ya = f_ours(x); yb = f_ref(x2)
    w = torch.randn(*ya.shape)
    close(name + " fwd", ya, yb, **kw)
    (ya * w).sum().backward(); (yb * w).sum().backward()
    close(name + " bwd", x.grad, x2.grad, **kw)

assert elem.available(), "libh618_elem.so not built"
for shape in [(1,), (7,), (1000,), (3, 1031), (64, 257)]:
    for nm, fo, fr in [
        ("sigmoid", elem.sigmoid, torch.sigmoid), ("tanh", elem.tanh, torch.tanh),
        ("leaky", lambda x: elem.leaky_relu(x, 0.1), lambda x: F.leaky_relu(x, 0.1)),
        ("elu", lambda x: elem.elu(x, 1.3), lambda x: F.elu(x, 1.3)),
        ("hardswish", elem.hardswish, F.hardswish), ("mish", elem.mish, F.mish), ("softplus", elem.softplus, F.softplus)]:
        grad_pair(fo, fr, *shape, name="%s%s" % (nm, shape), rtol=1e-3, atol=1e-4)
for shape in [(5, 1), (5, 3), (4, 10), (9, 1000), (2, 3, 129)]:
    grad_pair(elem.softmax, lambda x: F.softmax(x, -1), *shape, name="softmax%s" % (shape,), rtol=1e-3, atol=1e-5)
    grad_pair(elem.log_softmax, lambda x: F.log_softmax(x, -1), *shape, name="logsoftmax%s" % (shape,), rtol=1e-3, atol=1e-4)
# extreme inputs
x = torch.tensor([[100., -100., 0., 50.]]); close("softmax extreme", elem.softmax(x), F.softmax(x, -1))
x = torch.tensor([-100., -30., 30., 100., 0.]); close("softplus extreme", elem.softplus(x), F.softplus(x)); close("mish extreme", elem.mish(x), F.mish(x))
# dropout: statistics, scale, backward uses the same mask, reproducible
torch.manual_seed(1); x = torch.ones(200000, requires_grad=True); y = elem.dropout(x, 0.3)
keep = (y != 0).float().mean().item(); checks += 1
if abs(keep - 0.7) > 0.01: fails += 1; print("FAIL dropout keep rate", keep)
close("dropout scale", y[y != 0], torch.full_like(y[y != 0], 1 / 0.7))
y.sum().backward(); close("dropout bwd mask", x.grad, (y.detach() != 0).float() / 0.7)
torch.manual_seed(5); a = elem.dropout(torch.ones(999), 0.5); torch.manual_seed(5); b = elem.dropout(torch.ones(999), 0.5); close("dropout repro", a, b)
close("dropout eval", elem.dropout(torch.ones(9), 0.5, False), torch.ones(9))
# losses
for n in (1, 5, 1000, 4097):
    for nm, fo, fr in [("mse", elem.mse_loss, F.mse_loss), ("l1", elem.l1_loss, F.l1_loss), ("smooth_l1", elem.smooth_l1_loss, F.smooth_l1_loss)]:
        x = (torch.randn(n) * 2).requires_grad_(); t = torch.randn(n); x2 = x.detach().clone().requires_grad_()
        la, lb = fo(x, t), fr(x2, t); la.backward(); lb.backward()
        close("%s%d loss" % (nm, n), la, lb, rtol=1e-4); close("%s%d grad" % (nm, n), x.grad, x2.grad)
    x = (torch.randn(n) * 6).requires_grad_(); t = torch.rand(n); x2 = x.detach().clone().requires_grad_()
    la, lb = elem.bce_with_logits(x, t), F.binary_cross_entropy_with_logits(x2, t); la.backward(); lb.backward()
    close("bce%d loss" % n, la, lb, rtol=1e-4); close("bce%d grad" % n, x.grad, x2.grad)
# pooling
for (H, W) in [(8, 8), (9, 7), (2, 2), (31, 33)]:
    grad_pair(elem.avg_pool2, lambda x: F.avg_pool2d(x, 2), 2, 3, H, W, name="avgpool%dx%d" % (H, W))
for (k, s, p, H, W) in [(3, 2, 0, 15, 17), (3, 2, 1, 16, 16), (3, 1, 1, 8, 9), (2, 2, 0, 9, 9), (5, 3, 2, 20, 20), (3, 3, 0, 10, 10)]:
    grad_pair(lambda x: elem.max_pool(x, k, s, p), lambda x: F.max_pool2d(x, k, s, p), 2, 3, H, W, name="maxpool k%d s%d p%d %dx%d" % (k, s, p, H, W))
for (H, W) in [(1, 1), (4, 4), (5, 9), (16, 17)]:
    grad_pair(elem.upsample_nearest2, lambda x: F.interpolate(x, scale_factor=2), 2, 3, H, W, name="nearest%dx%d" % (H, W))
    grad_pair(elem.upsample_bilinear2, lambda x: F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), 2, 3, H, W, name="bilinear%dx%d" % (H, W))
# uint8
img = torch.randint(0, 256, (3, 3, 21, 19), dtype=torch.uint8); mean = [0.485, 0.456, 0.406]; std = [0.229, 0.224, 0.225]
ref = (img.float() / 255 - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
close("u8 nchw", elem.normalize_u8(img, mean, std), ref, rtol=1e-4, atol=1e-4)
hwc = img.permute(0, 2, 3, 1).contiguous(); close("u8 nhwc", elem.normalize_u8(hwc, mean, std, nhwc=True), ref, rtol=1e-4, atol=1e-4)
hwc = torch.randint(0, 256, (2, 40, 40, 3), dtype=torch.uint8)
ref = (hwc.permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5; close("u8 nhwc 40x40", elem.normalize_u8(hwc, [0.5] * 3, [0.5] * 3, nhwc=True), ref, rtol=1e-4, atol=1e-4)
# batchnorm1d, training and running stats
for (N, C) in [(2, 3), (64, 100), (257, 33), (128, 256)]:
    a = nn.BatchNorm1d(C); b = copy.deepcopy(a)
    with torch.no_grad(): a.weight.uniform_(0.5, 1.5); a.bias.normal_(); b.load_state_dict(a.state_dict())
    elem.patch(nn.Sequential(a))
    seq = nn.Sequential(a); elem.patch(seq)
    x = torch.randn(N, C) * 2 + 1; xa = x.clone().requires_grad_(); xb = x.clone().requires_grad_(); w = torch.randn(N, C)
    ya, yb = a(xa), b(xb); close("bn1d fwd %d,%d" % (N, C), ya, yb, atol=1e-4)
    (ya * w).sum().backward(); (yb * w).sum().backward()
    close("bn1d dx", xa.grad, xb.grad, atol=1e-4, rtol=1e-3); close("bn1d dgamma", a.weight.grad, b.weight.grad, atol=1e-3, rtol=1e-3); close("bn1d dbeta", a.bias.grad, b.bias.grad, atol=1e-3, rtol=1e-3)
    close("bn1d running_mean", a.running_mean, b.running_mean, atol=1e-5); close("bn1d running_var", a.running_var, b.running_var, rtol=1e-3)
    checks += 1
    if int(a.num_batches_tracked) != 1: fails += 1; print("FAIL num_batches_tracked")
# var
for shp in [(3, 5), (100, 1031), (2, 3, 64)]:
    for ub in (True, False):
        x = torch.randn(*shp).requires_grad_(); x2 = x.detach().clone().requires_grad_(); w = torch.randn(shp[:-1])
        va, vb = elem.var(x, -1, ub), x2.var(-1, unbiased=ub); close("var", va, vb, rtol=1e-4)
        (va * w).sum().backward(); (vb * w).sum().backward(); close("var grad", x.grad, x2.grad, atol=1e-4)
# embedding incl duplicates
w = torch.randn(50, 37, requires_grad=True); w2 = w.detach().clone().requires_grad_(); ids = torch.randint(0, 50, (4, 23)); g = torch.randn(4, 23, 37)
ea, eb = elem.embedding(ids, w), F.embedding(ids, w2); close("embedding", ea, eb); (ea * g).sum().backward(); (eb * g).sum().backward(); close("embedding grad", w.grad, w2.grad, atol=1e-4)
checks += 1
try: elem.embedding(torch.tensor([50]), w); fails += 1; print("FAIL embedding oob not raised")
except IndexError: pass
# conv transpose
ct = nn.ConvTranspose2d(5, 7, 2, 2); x = torch.randn(2, 5, 6, 9); close("convT2x2", elem.conv_transpose2x2(x, ct.weight, ct.bias), ct(x), atol=1e-4)
# optimizers
def run(opt_cls, **kw):
    torch.manual_seed(3); m = nn.Sequential(nn.Linear(9, 33), nn.Tanh(), nn.Linear(33, 2)); o = opt_cls(m.parameters(), **kw)
    xs = torch.randn(16, 9)
    for _ in range(6):
        o.zero_grad(); m(xs).pow(2).mean().backward(); o.step()
    return torch.cat([p.detach().flatten() for p in m.parameters()])
close("AdamW", run(elem.AdamW, lr=1e-2, weight_decay=0.05), run(torch.optim.AdamW, lr=1e-2, weight_decay=0.05), rtol=1e-4, atol=1e-6)
close("SGD plain", run(elem.SGD, lr=0.1), run(torch.optim.SGD, lr=0.1), rtol=1e-4, atol=1e-6)
close("SGD momentum wd", run(elem.SGD, lr=0.1, momentum=0.9, weight_decay=1e-3), run(torch.optim.SGD, lr=0.1, momentum=0.9, weight_decay=1e-3), rtol=1e-4, atol=1e-6)
close("SGD nesterov", run(elem.SGD, lr=0.1, momentum=0.9, nesterov=True), run(torch.optim.SGD, lr=0.1, momentum=0.9, nesterov=True), rtol=1e-4, atol=1e-6)
# clip_grad_norm_
for mx in (0.01, 1e6):
    ps = [torch.randn(40, 7), torch.randn(1000), torch.randn(3)]; ga = [p.clone() for p in ps]; gb = [p.clone() for p in ps]
    pa = [nn.Parameter(torch.zeros_like(p)) for p in ps]; pb = [nn.Parameter(torch.zeros_like(p)) for p in ps]
    for p, g in zip(pa, ga): p.grad = g
    for p, g in zip(pb, gb): p.grad = g
    close("clip norm", elem.clip_grad_norm_(pa, mx), nn.utils.clip_grad_norm_(pb, mx), rtol=1e-5)
    for a_, b_ in zip(pa, pb): close("clip grads", a_.grad, b_.grad, rtol=1e-5, atol=1e-7)
# patch / deepcopy / unpatch
m = nn.Sequential(nn.Linear(8, 16), nn.Mish(), nn.Dropout(0.2), nn.Linear(16, 4), nn.Softmax(-1))
n = elem.patch(m); checks += 1
if n != 2: fails += 1; print("FAIL patch count", n)
m2 = copy.deepcopy(m); checks += 1
if m2[1].forward.__self__ is not m2[1]: fails += 1; print("FAIL deepcopy binding")
m.eval(); close("patched model", m(torch.randn(5, 8)).sum(1), torch.ones(5), atol=1e-5)
elem.unpatch(m); checks += 1
if "forward" in m[1].__dict__: fails += 1; print("FAIL unpatch")
print("%d checks, %d failures" % (checks, fails)); sys.exit(1 if fails else 0)
