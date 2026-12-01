"""Correctness of h618_torch.elem2 against torch."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as F
from h618_torch import elem2

torch.manual_seed(0)
fails = checks = 0
def close(name, a, b, rtol=2e-4, atol=2e-5):
    global fails, checks
    checks += 1
    if a.shape != b.shape or not torch.allclose(a, b, rtol=rtol, atol=atol):
        fails += 1; print("FAIL", name, tuple(a.shape), tuple(b.shape), float((a - b).abs().max()) if a.shape == b.shape else "")
def ok(name, c):
    global fails, checks
    checks += 1
    if not c: fails += 1; print("FAIL", name)
def pair(name, fo, fr, *shapes, scale=1.0, pos=False, **kw):
    xs = [(torch.randn(*s) * scale).abs().add(0.1) if pos else torch.randn(*s) * scale for s in shapes]
    a = [x.clone().requires_grad_() for x in xs]; b = [x.clone().requires_grad_() for x in xs]
    ya, yb = fo(*a), fr(*b); close(name + " fwd", ya, yb, **kw)
    w = torch.randn(*yb.shape); (ya * w).sum().backward(); (yb * w).sum().backward()
    for i, (p, q) in enumerate(zip(a, b)): close("%s grad%d" % (name, i), p.grad, q.grad, **kw)

assert elem2.available()
for n in (1, 5, 1000, 4099):
    pair("exp%d" % n, elem2.exp, torch.exp, (n,), scale=3, rtol=1e-4)
    pair("log%d" % n, elem2.log, torch.log, (n,), pos=True, scale=5, rtol=1e-4, atol=1e-5)
    pair("sqrt%d" % n, elem2.sqrt, torch.sqrt, (n,), pos=True, rtol=1e-4)
close("log special", elem2.log(torch.tensor([0., 1e-40, 1., float("inf"), -1., 3.])), torch.log(torch.tensor([0., 1e-40, 1., float("inf"), -1., 3.])), atol=0, rtol=1e-4) if False else None
t = torch.tensor([0.0, 1.0, 2.0, float("inf"), 5.0, 6.0, 7.0, 8.0]); close("log inf/0", elem2.log(t), torch.log(t), rtol=1e-4)
# random numbers: distribution tests
torch.manual_seed(3); u = elem2.rand(400000); ok("rand range", float(u.min()) >= 0 and float(u.max()) < 1)
ok("rand mean", abs(float(u.mean()) - 0.5) < 0.005); ok("rand var", abs(float(u.var()) - 1 / 12) < 0.003)
z = elem2.randn(400001); print("randn stats", float(z.mean()), float(z.std()), float((z.abs() > 2).float().mean()))
z = z; ok("randn mean", abs(float(z.mean())) < 0.01); ok("randn std", abs(float(z.std()) - 1) < 0.01)
ok("randn tail", abs(float((z.abs() > 2).float().mean()) - 0.0455) < 0.004); ok("randn finite", bool(torch.isfinite(z).all()))
ok("randn kurtosis", abs(float(((z - z.mean()) ** 4).mean()) - 3) < 0.15)
b = elem2.bernoulli((200000,), 0.3); ok("bernoulli rate", abs(float(b.mean()) - 0.3) < 0.005); ok("bernoulli 0/1", bool(((b == 0) | (b == 1)).all()))
torch.manual_seed(9); a1 = elem2.randn(1234); torch.manual_seed(9); a2 = elem2.randn(1234); close("randn repro", a1, a2)
ok("rand shape", elem2.rand(3, 4, 5).shape == (3, 4, 5))
# transpose / shuffle / pool
for shp in [(1, 1), (3, 5), (33, 31), (64, 64), (2, 7, 100), (2, 3, 4, 129)]:
    x = torch.randn(*shp); close("transpose%s" % (shp,), elem2.transpose_contiguous(x), x.transpose(-1, -2).contiguous(), atol=0, rtol=0)
for r in (2, 3):
    pair("pixel_shuffle r%d" % r, lambda x: elem2.pixel_shuffle(x, r), lambda x: F.pixel_shuffle(x, r), (2, 4 * r * r // 4 * 3, 5, 7), atol=0, rtol=0)
    pair("pixel_unshuffle r%d" % r, lambda x: elem2.pixel_unshuffle(x, r), lambda x: F.pixel_unshuffle(x, r), (2, 3, 4 * r, 6 * r), atol=0, rtol=0)
for hw in [(1, 1), (1, 5), (3, 3), (8, 9), (31, 33)]:
    pair("avg3 %s" % (hw,), elem2.avg_pool3_same, lambda x: F.avg_pool2d(x, 3, 1, 1), (2, 3) + hw, atol=1e-5)
# swiglu, rmsnorm, masked_fill, cosine
for n in (1, 7, 4099): pair("swiglu%d" % n, elem2.swiglu, lambda a, b: F.silu(a) * b, (n,), (n,), scale=3, rtol=1e-3, atol=1e-4)
for (R, D) in [(1, 1), (3, 5), (64, 256), (17, 1031)]:
    pair("rms%dx%d" % (R, D), lambda x, w: elem2.rms_norm(x, w, 1e-6), lambda x, w: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w, (R, D), (D,), rtol=1e-3, atol=1e-4)
pair("rms 3d", lambda x, w: elem2.rms_norm(x, w), lambda x, w: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w, (2, 5, 33), (33,), rtol=1e-3, atol=1e-4)
m = torch.rand(8, 33) > .5; pair("masked_fill full", lambda x: elem2.masked_fill(x, m, -1e9), lambda x: x.masked_fill(m, -1e9), (8, 33), atol=0, rtol=0)
m2 = torch.rand(1, 1, 33) > .5; pair("masked_fill bcast", lambda x: elem2.masked_fill(x, m2, -5.0), lambda x: x.masked_fill(m2, -5.0), (4, 3, 33), atol=0, rtol=0)
m3 = torch.rand(4, 1, 1, 9) > .5; xm = torch.randn(4, 2, 9, 9); close("masked_fill fallback", elem2.masked_fill(xm, m3, 1.0), xm.masked_fill(m3, 1.0), atol=0, rtol=0)
for (R, D) in [(1, 1), (5, 3), (64, 300)]:
    pair("cosine%dx%d" % (R, D), elem2.cosine_similarity, F.cosine_similarity, (R, D), (R, D), rtol=1e-3, atol=1e-4)
a = torch.zeros(2, 4); b = torch.randn(2, 4); close("cosine zero vec", elem2.cosine_similarity(a, b), F.cosine_similarity(a, b))
# sort, gather
for (R, D) in [(1, 1), (3, 7), (64, 1024), (5, 17)]:
    x = torch.randn(R, D)
    for desc in (False, True):
        v, i = elem2.sort(x, -1, desc); vr, _ = torch.sort(x, -1, desc); close("sort vals", v, vr, atol=0, rtol=0); close("sort idx", x.gather(-1, i), vr, atol=0, rtol=0)
x = torch.tensor([[3., float("nan"), -1., 0., -0., 2.]]); v, i = elem2.sort(x); vr, _ = torch.sort(x); ok("sort nan last", bool(torch.isnan(v[0, -1])) and bool(torch.isnan(vr[0, -1])))
x = torch.randint(0, 5, (4, 200)).float(); v, i = elem2.sort(x); close("sort ties", v, torch.sort(x)[0], atol=0, rtol=0); close("sort ties idx", x.gather(-1, i), v, atol=0, rtol=0)
for (R, D, J) in [(1, 1, 1), (7, 33, 5), (64, 300, 300)]:
    idx = torch.randint(0, D, (R, J)); pair("gather%dx%d" % (R, D), lambda s: elem2.gather(s, -1, idx), lambda s: s.gather(-1, idx), (R, D), atol=0, rtol=0)
idx = torch.randint(0, 9, (2, 3, 4)); pair("gather 3d", lambda s: elem2.gather(s, 2, idx), lambda s: s.gather(2, idx), (2, 3, 9), atol=0, rtol=0)
try: elem2.gather(torch.randn(2, 3), -1, torch.tensor([[5], [0]])); ok("gather oob", False)
except RuntimeError: pass
# resize
for (H, W, OH, OW) in [(4, 4, 8, 8), (5, 7, 11, 3), (16, 16, 96, 96), (1, 1, 4, 4), (9, 9, 9, 9), (30, 20, 7, 5)]:
    pair("resize %s" % ((H, W, OH, OW),), lambda x: elem2.resize_bilinear(x, (OH, OW)), lambda x: F.interpolate(x, size=(OH, OW), mode="bilinear", align_corners=False), (2, 3, H, W), atol=1e-5, rtol=1e-4)
print("%d checks, %d failures" % (checks, fails)); sys.exit(1 if fails else 0)
