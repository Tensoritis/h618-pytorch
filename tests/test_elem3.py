import copy, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn as nn, torch.nn.functional as F
from h618_torch import elem3
torch.manual_seed(0); fails = checks = 0
def close(n, a, b, rtol=2e-4, atol=2e-5):
    global fails, checks; checks += 1
    if a.shape != b.shape or not torch.allclose(a, b, rtol=rtol, atol=atol): fails += 1; print("FAIL", n, float((a - b).abs().max()) if a.shape == b.shape else (tuple(a.shape), tuple(b.shape)))
def ok(n, c):
    global fails, checks; checks += 1
    if not c: fails += 1; print("FAIL", n)
def pair(name, fo, fr, *shapes, **kw):
    xs = [torch.randn(*s) * 2 for s in shapes]; a = [x.clone().requires_grad_() for x in xs]; b = [x.clone().requires_grad_() for x in xs]
    ya, yb = fo(*a), fr(*b); close(name + " fwd", ya, yb, **kw); w = torch.randn(*yb.shape); (ya * w).sum().backward(); (yb * w).sum().backward()
    for i, (p, q) in enumerate(zip(a, b)): close("%s grad%d" % (name, i), p.grad, q.grad, **kw)
assert elem3.available()
for n in (1, 7, 4099):
    pair("sigmoid%d" % n, elem3.sigmoid, torch.sigmoid, (n,), rtol=1e-3, atol=1e-4); pair("tanh%d" % n, elem3.tanh, torch.tanh, (n,), rtol=1e-3, atol=1e-4)
for (H, W, OH, OW) in [(4, 4, 8, 8), (5, 7, 11, 3), (16, 16, 40, 40), (1, 1, 4, 4), (9, 9, 9, 9), (30, 20, 7, 5), (3, 3, 2, 2)]:
    pair("bicubic %s" % ((H, W, OH, OW),), lambda x: elem3.resize_bicubic(x, (OH, OW)), lambda x: F.interpolate(x, size=(OH, OW), mode="bicubic", align_corners=False), (2, 3, H, W), rtol=1e-3, atol=1e-4)
for pads in [(1, 1, 1, 1), (2, 0, 1, 3), (0, 0, 0, 0), (5, 5, 5, 5)]:
    pair("pad %s" % (pads,), lambda x: elem3.pad2d(x, pads, 0.5), lambda x: F.pad(x, pads, value=0.5), (2, 3, 6, 7), atol=0, rtol=0)
ok("pad negative falls back", elem3.pad2d(torch.randn(1, 1, 5, 5), (-1, -1, 0, 0)).shape == (1, 1, 5, 3))
for (H, W, OH, OW) in [(8, 8, 2, 2), (7, 9, 3, 4), (13, 5, 7, 7), (5, 5, 5, 5), (6, 6, 1, 1), (4, 4, 6, 6)]:
    pair("adaptive %s" % ((H, W, OH, OW),), lambda x: elem3.adaptive_avg_pool2d(x, (OH, OW)), lambda x: F.adaptive_avg_pool2d(x, (OH, OW)), (2, 3, H, W), rtol=1e-4, atol=1e-5)
x = torch.randn(3, 5, 8, 9); wt, bs = torch.randn(5), torch.randn(5)
close("instance_norm", elem3.instance_norm(x, wt, bs), F.instance_norm(x, None, None, wt, bs, True, 0.1, 1e-5), rtol=1e-3, atol=1e-4)
pair("instance_norm grad", lambda t: elem3.instance_norm(t), lambda t: F.instance_norm(t), (2, 4, 6, 6), rtol=1e-3, atol=1e-4)
m = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Tanh(), nn.InstanceNorm2d(4, affine=True), nn.ZeroPad2d(1), nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(36, 2), nn.Sigmoid())
ref = copy.deepcopy(m); ok("patch count", elem3.patch(m) == 3)   # Tanh, InstanceNorm, AdaptiveAvgPool; ZeroPad2d and Sigmoid are off in USE; m2 = copy.deepcopy(m); ok("deepcopy", m2[1].forward.__self__ is m2[1])
x = torch.randn(2, 3, 6, 6); close("patched model", m(x), ref(x), rtol=1e-3, atol=1e-4); elem3.unpatch(m); ok("unpatch", "forward" not in m[1].__dict__)

# ---- data loading: fused crop + flip + normalize
for (N, C, H, W, crop, pad, nhwc) in [(5, 3, 32, 32, 32, 4, False), (4, 3, 20, 37, (16, 24), 2, False), (3, 1, 9, 9, None, 0, False), (6, 3, 40, 40, 32, 0, True), (2, 3, 33, 17, (33, 17), 3, True), (4, 3, 64, 64, 56, 0, False)]:
    img = torch.randint(0, 256, (N, H, W, C) if nhwc else (N, C, H, W), dtype=torch.uint8); mean, std = [0.5, 0.4, 0.3][:C], [0.2, 0.25, 0.3][:C]
    for seed in range(3):
        torch.manual_seed(seed); a = elem3.augment_u8(img, crop, pad, 0.5, mean, std, nhwc)
        torch.manual_seed(seed); oh, ow = (H, W) if crop is None else ((crop, crop) if isinstance(crop, int) else crop)
        dy = torch.randint(0, H + 2 * pad - oh + 1, (N,), dtype=torch.int32); dx = torch.randint(0, W + 2 * pad - ow + 1, (N,), dtype=torch.int32); fl = (torch.rand(N) < 0.5).to(torch.uint8)
        sc = (1 / (255 * torch.tensor(std))); bi = -torch.tensor(mean) / torch.tensor(std)
        close("augment %s seed%d" % ((N, C, H, W, crop, pad, nhwc), seed), a, elem3._augment_ref(img, oh, ow, pad, dy, dx, fl, sc, bi, nhwc), rtol=1e-5, atol=1e-5)
imgs = torch.randint(0, 256, (50, 3, 16, 16), dtype=torch.uint8); labs = torch.arange(50)
L = elem3.U8Loader(imgs, labs, 16, shuffle=True, crop=16, pad=2, flip_p=0.5, mean=(0.5,), std=(0.5,)); seen = torch.cat([y for _, y in L]); ok("loader covers every sample once", sorted(seen.tolist()) == list(range(50)) and len(L) == 4)
ok("loader prefetch same coverage", sorted(torch.cat([y for _, y in elem3.U8Loader(imgs, labs, 16, prefetch=True, crop=16, pad=2)]).tolist()) == list(range(50)))
ok("loader drop_last", len(list(elem3.U8Loader(imgs, labs, 16, drop_last=True))) == 3)
xb, yb = next(iter(elem3.U8Loader(imgs, labs, 8, shuffle=False, mean=(0.0,), std=(1.0,)))); close("loader no-aug values", xb, imgs[:8].float() / 255, rtol=1e-6, atol=1e-6)
print("%d checks, %d failures" % (checks, fails)); sys.exit(1 if fails else 0)
