"""100 architecture / feature cases, each trained and run for inference three ways:
torch default | torch with oneDNN off | h618_torch.everything.patch (+ elem.AdamW).
usage: python bench/arch_suite.py START END     (slice of the case list)"""
import copy, os, sys, time, math, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import everything, elem, autolayer
autolayer.REPS = 2
torch.set_num_threads(4); torch.manual_seed(0)
CASES = []
def case(name, mk, mkx, loss="ce", nc=10): CASES.append((name, mk, mkx, loss, nc))
def cbr(i, o, k=3, s=1, g=1, act=nn.ReLU): return [nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), act()]
img = lambda b=4, c=3, s=32: (lambda: torch.randn(b, c, s, s))
# 1. plain / VGG-like CNNs (8)
for w, d, act in [(16, 2, nn.ReLU), (32, 2, nn.ReLU), (16, 3, nn.LeakyReLU), (24, 3, nn.ELU), (16, 2, nn.Mish), (32, 3, nn.SiLU), (16, 4, nn.GELU), (32, 1, nn.Hardswish)]:
    def mk(w=w, d=d, act=act):
        L, c = [], 3
        for i in range(d): L += cbr(c, w * (i + 1), 3, 1, 1, act) + [nn.MaxPool2d(2)]; c = w * (i + 1)
        return nn.Sequential(*L, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10))
    case(f"vgg w{w} d{d} {act.__name__}", mk, img(4, 3, 32 if d < 4 else 48))
# 2. ResNet-ish (8)
class Block(nn.Module):
    def __init__(s, i, o, st): super().__init__(); s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = nn.BatchNorm2d(o); s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o); s.sk = None if (i == o and st == 1) else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o))
    def forward(s, x): y = s.b2(s.c2(F.relu(s.b1(s.c1(x))))); return F.relu(y + (x if s.sk is None else s.sk(x)))
class Bott(nn.Module):
    def __init__(s, i, o, st): super().__init__(); m = o // 4; s.net = nn.Sequential(nn.Conv2d(i, m, 1, bias=False), nn.BatchNorm2d(m), nn.ReLU(), nn.Conv2d(m, m, 3, st, 1, bias=False), nn.BatchNorm2d(m), nn.ReLU(), nn.Conv2d(m, o, 1, bias=False), nn.BatchNorm2d(o)); s.sk = None if (i == o and st == 1) else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o))
    def forward(s, x): return F.relu(s.net(x) + (x if s.sk is None else s.sk(x)))
def resnet(blk, w, n, stem7=False):
    L = [nn.Conv2d(3, w, 7 if stem7 else 3, 2 if stem7 else 1, 3 if stem7 else 1, bias=False), nn.BatchNorm2d(w), nn.ReLU()]; c = w
    for i in range(n):
        o = w * 2 ** i; L += [blk(c, o, 1 if i == 0 else 2), blk(o, o, 1)]; c = o
    return nn.Sequential(*L, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10))
for blk, w, n, s7 in [(Block, 16, 2, False), (Block, 16, 3, False), (Block, 32, 2, False), (Block, 16, 2, True), (Bott, 32, 2, False), (Bott, 32, 3, False), (Bott, 64, 2, False), (Block, 24, 3, True)]:
    case(f"resnet {blk.__name__} w{w} n{n}{' stem7' if s7 else ''}", lambda blk=blk, w=w, n=n, s7=s7: resnet(blk, w, n, s7), img(4, 3, 32 if not s7 else 64))
# 3. MobileNet V1 / V2 / V3-ish (8)
class IR(nn.Module):
    def __init__(s, i, o, st, e, k=3, act=nn.ReLU6): super().__init__(); m = i * e; s.net = nn.Sequential(*(cbr(i, m, 1, act=act) if e != 1 else []), *cbr(m, m, k, st, m, act), nn.Conv2d(m, o, 1, bias=False), nn.BatchNorm2d(o)); s.res = st == 1 and i == o
    def forward(s, x): return x + s.net(x) if s.res else s.net(x)
def mbv2(w, e, k=3, act=nn.ReLU6):
    L = cbr(3, w, 3, 2, act=act); c = w
    for o, st in [(w, 1), (w * 2, 2), (w * 2, 1), (w * 4, 2), (w * 4, 1)]: L.append(IR(c, o, st, e, k, act)); c = o
    return nn.Sequential(*L, *cbr(c, c * 2, 1, act=act), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c * 2, 10))
for w, e, k, act in [(8, 2, 3, nn.ReLU6), (16, 4, 3, nn.ReLU6), (16, 6, 3, nn.ReLU6), (16, 4, 5, nn.ReLU6), (16, 4, 3, nn.Hardswish), (24, 4, 3, nn.SiLU), (16, 3, 5, nn.Hardswish), (32, 2, 3, nn.ReLU6)]:
    case(f"mbv2 w{w} e{e} k{k} {act.__name__}", lambda w=w, e=e, k=k, act=act: mbv2(w, e, k, act), img(4, 3, 64))
def mbv1(w): L = cbr(3, w, 3, 2); c = w; [L.extend(cbr(c, c, 3, st, c) + cbr(c, o, 1)) or None for (o, st) in [(w * 2, 1), (w * 4, 2), (w * 4, 1), (w * 8, 2)] for c in [c]]; return L
case("mobilenet v1 w16", lambda: nn.Sequential(*cbr(3, 16, 3, 2), *cbr(16, 16, 3, 1, 16), *cbr(16, 32, 1), *cbr(32, 32, 3, 2, 32), *cbr(32, 64, 1), *cbr(64, 64, 3, 1, 64), *cbr(64, 64, 1), *cbr(64, 64, 3, 2, 64), *cbr(64, 128, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10)), img(4, 3, 64))
# 4. ConvNeXt-ish (6): dw7x7 + LayerNorm over channels + MLP
class LN2d(nn.Module):
    def __init__(s, c): super().__init__(); s.ln = nn.LayerNorm(c)
    def forward(s, x): return s.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
class CNBlock(nn.Module):
    def __init__(s, c, k=7, act=nn.GELU): super().__init__(); s.dw = nn.Conv2d(c, c, k, padding=k // 2, groups=c); s.ln = nn.LayerNorm(c); s.p1 = nn.Linear(c, 4 * c); s.act = act(); s.p2 = nn.Linear(4 * c, c)
    def forward(s, x): y = s.dw(x).permute(0, 2, 3, 1); y = s.p2(s.act(s.p1(s.ln(y)))); return x + y.permute(0, 3, 1, 2)
for c, n, k, act in [(16, 1, 7, nn.GELU), (16, 2, 7, nn.GELU), (24, 2, 5, nn.GELU), (16, 2, 7, nn.SiLU), (32, 1, 3, nn.GELU), (16, 3, 7, nn.Mish)]:
    case(f"convnext c{c} n{n} k{k} {act.__name__}", lambda c=c, n=n, k=k, act=act: nn.Sequential(nn.Conv2d(3, c, 4, 4), LN2d(c), *[CNBlock(c, k, act) for _ in range(n)], nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10)), img(4, 3, 32))
# 5. SqueezeNet / ShuffleNet / DenseNet-ish (11)
class Fire(nn.Module):
    def __init__(s, i, sq, e): super().__init__(); s.s = nn.Conv2d(i, sq, 1); s.e1 = nn.Conv2d(sq, e, 1); s.e3 = nn.Conv2d(sq, e, 3, padding=1)
    def forward(s, x): x = F.relu(s.s(x)); return torch.cat([F.relu(s.e1(x)), F.relu(s.e3(x))], 1)
for sq, e, n in [(8, 16, 2), (8, 16, 3), (16, 32, 2)]:
    case(f"squeezenet sq{sq} e{e} n{n}", lambda sq=sq, e=e, n=n: nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(), *[m for i in range(n) for m in (Fire(32 if i == 0 else 2 * e, sq, e),)], nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2 * e, 10)), img(4, 3, 48))
class Shuffle(nn.Module):
    def __init__(s, c, g): super().__init__(); s.g = g; s.net = nn.Sequential(nn.Conv2d(c, c, 1, groups=g, bias=False), nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False), nn.BatchNorm2d(c), nn.Conv2d(c, c, 1, groups=g, bias=False), nn.BatchNorm2d(c))
    def forward(s, x): y = s.net(x); b, c, h, w = y.shape; y = y.view(b, s.g, c // s.g, h, w).transpose(1, 2).reshape(b, c, h, w); return F.relu(x + y)
for c, g, n in [(32, 2, 2), (48, 3, 2), (64, 4, 3), (32, 4, 1)]:
    case(f"shufflenet c{c} g{g} n{n}", lambda c=c, g=g, n=n: nn.Sequential(*cbr(3, c, 3, 2), *[Shuffle(c, g) for _ in range(n)], nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10)), img(4, 3, 48))
class Dense(nn.Module):
    def __init__(s, c, g, n): super().__init__(); s.L = nn.ModuleList([nn.Sequential(nn.BatchNorm2d(c + i * g), nn.ReLU(), nn.Conv2d(c + i * g, g, 3, padding=1, bias=False)) for i in range(n)])
    def forward(s, x):
        for l in s.L: x = torch.cat([x, l(x)], 1)
        return x
for g, n in [(8, 3), (12, 4), (8, 5), (16, 3)]:
    case(f"densenet g{g} n{n}", lambda g=g, n=n: nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), Dense(16, g, n), nn.BatchNorm2d(16 + g * n), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16 + g * n, 10)), img(4, 3, 32))
# 6. U-Nets / segmentation (8)
class UNet(nn.Module):
    def __init__(s, c=16, up="convT", pool="max", norm="bn", ncls=2):
        super().__init__(); N = (lambda ch: nn.BatchNorm2d(ch)) if norm == "bn" else (lambda ch: nn.InstanceNorm2d(ch, affine=True)) if norm == "in" else (lambda ch: nn.GroupNorm(4, ch))
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), N(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1, bias=False), N(o), nn.ReLU())
        s.e1, s.e2, s.e3 = blk(3, c), blk(c, 2 * c), blk(2 * c, 4 * c); s.pool = nn.MaxPool2d(2) if pool == "max" else nn.AvgPool2d(2); s.up = up
        if up == "convT": s.u2, s.u1 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), nn.ConvTranspose2d(2 * c, c, 2, 2)
        elif up == "convT4": s.u2, s.u1 = nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1), nn.ConvTranspose2d(2 * c, c, 4, 2, 1)
        elif up == "bilinear": s.u2, s.u1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(4 * c, 2 * c, 1)), nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(2 * c, c, 1))
        elif up == "nearest": s.u2, s.u1 = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(4 * c, 2 * c, 1)), nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(2 * c, c, 1))
        else: s.u2, s.u1 = nn.Sequential(nn.Conv2d(4 * c, 8 * c, 1), nn.PixelShuffle(2)), nn.Sequential(nn.Conv2d(2 * c, 4 * c, 1), nn.PixelShuffle(2))
        s.d2, s.d1 = blk(4 * c, 2 * c), blk(2 * c, c); s.out = nn.Conv2d(c, ncls, 1)
    def forward(s, x):
        a = s.e1(x); b = s.e2(s.pool(a)); m = s.e3(s.pool(b)); y = s.d2(torch.cat([s.u2(m), b], 1)); y = s.d1(torch.cat([s.u1(y), a], 1)); return s.out(y)
for c, up, pool, norm in [(8, "convT", "max", "bn"), (16, "convT", "max", "bn"), (8, "convT4", "max", "bn"), (8, "bilinear", "max", "bn"), (8, "nearest", "avg", "bn"), (8, "ps", "max", "bn"), (8, "convT", "max", "in"), (8, "convT", "max", "gn")]:
    case(f"unet c{c} {up} {pool} {norm}", lambda c=c, up=up, pool=pool, norm=norm: UNet(c, up, pool, norm), img(2, 3, 32), loss="mse")
# 7. Autoencoders / VAE / GANs (10)
class AE(nn.Module):
    def __init__(s, c=16, z=32, vae=False, act=nn.ReLU): super().__init__(); s.vae = vae; s.enc = nn.Sequential(nn.Conv2d(3, c, 4, 2, 1), act(), nn.Conv2d(c, 2 * c, 4, 2, 1), act(), nn.Flatten()); s.mu = nn.Linear(2 * c * 64, z); s.lv = nn.Linear(2 * c * 64, z) if vae else None; s.fc = nn.Linear(z, 2 * c * 64); s.c = c; s.dec = nn.Sequential(act(), nn.ConvTranspose2d(2 * c, c, 4, 2, 1), act(), nn.ConvTranspose2d(c, 3, 4, 2, 1))
    def forward(s, x):
        h = s.enc(x); mu = s.mu(h)
        if s.vae: z = mu + torch.randn_like(mu) * torch.exp(0.5 * s.lv(h))
        else: z = mu
        return s.dec(s.fc(z).view(x.shape[0], 2 * s.c, 8, 8))
for c, z, vae, act in [(16, 32, False, nn.ReLU), (16, 32, True, nn.ReLU), (32, 64, False, nn.LeakyReLU), (16, 16, True, nn.ELU)]:
    case(f"{'vae' if vae else 'ae'} c{c} z{z} {act.__name__}", lambda c=c, z=z, vae=vae, act=act: AE(c, z, vae, act), img(4, 3, 32), loss="mse")
class Gen(nn.Module):
    def __init__(s, z=32, c=16, norm="bn"): super().__init__(); N = (lambda ch: nn.BatchNorm2d(ch)) if norm == "bn" else (lambda ch: nn.InstanceNorm2d(ch, affine=True)); s.net = nn.Sequential(nn.ConvTranspose2d(z, 4 * c, 4, 1, 0), N(4 * c), nn.ReLU(), nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1), N(2 * c), nn.ReLU(), nn.ConvTranspose2d(2 * c, c, 4, 2, 1), N(c), nn.ReLU(), nn.ConvTranspose2d(c, 3, 4, 2, 1), nn.Tanh())
    def forward(s, x): return s.net(x)
class Disc(nn.Module):
    def __init__(s, c=16, norm="bn", act=nn.LeakyReLU): super().__init__(); N = (lambda ch: nn.BatchNorm2d(ch)) if norm == "bn" else (lambda ch: nn.InstanceNorm2d(ch, affine=True)); s.net = nn.Sequential(nn.Conv2d(3, c, 4, 2, 1), act(0.2) if act is nn.LeakyReLU else act(), nn.Conv2d(c, 2 * c, 4, 2, 1), N(2 * c), act(0.2) if act is nn.LeakyReLU else act(), nn.Conv2d(2 * c, 4 * c, 4, 2, 1), N(4 * c), act(0.2) if act is nn.LeakyReLU else act(), nn.Conv2d(4 * c, 1, 4, 1, 0), nn.Flatten())
    def forward(s, x): return s.net(x)
for z, c, norm in [(32, 16, "bn"), (32, 16, "in"), (64, 32, "bn")]:
    case(f"dcgan gen z{z} c{c} {norm}", lambda z=z, c=c, norm=norm: Gen(z, c, norm), lambda z=z: torch.randn(4, z, 1, 1), loss="mse")
for c, norm, act in [(16, "bn", nn.LeakyReLU), (16, "in", nn.LeakyReLU), (32, "bn", nn.SiLU)]:
    case(f"dcgan disc c{c} {norm} {act.__name__}", lambda c=c, norm=norm, act=act: Disc(c, norm, act), img(4, 3, 32), loss="bce")
# 8. MLPs (12)
for d, h, norm, act, drop in [(64, 128, "bn", nn.ReLU, 0.0), (64, 256, "bn", nn.Mish, 0.2), (128, 256, "ln", nn.GELU, 0.1), (64, 128, "none", nn.ELU, 0.5), (256, 512, "bn", nn.LeakyReLU, 0.3), (32, 64, "ln", nn.SiLU, 0.0), (128, 128, "bn", nn.Tanh, 0.0), (64, 256, "bn", nn.Sigmoid, 0.0), (128, 512, "ln", nn.Hardswish, 0.1), (512, 512, "bn", nn.ReLU, 0.5), (16, 32, "none", nn.Softplus, 0.0), (256, 256, "ln", nn.Mish, 0.2)]:
    def mk(d=d, h=h, norm=norm, act=act, drop=drop):
        Nz = (lambda n: nn.BatchNorm1d(n)) if norm == "bn" else (lambda n: nn.LayerNorm(n)) if norm == "ln" else (lambda n: nn.Identity())
        return nn.Sequential(nn.Linear(d, h), Nz(h), act(), nn.Dropout(drop), nn.Linear(h, h), Nz(h), act(), nn.Dropout(drop), nn.Linear(h, 10))
    case(f"mlp d{d} h{h} {norm} {act.__name__} drop{drop}", mk, lambda d=d: torch.randn(64, d))
# 9. 1-D CNN / TCN / recurrent (15)
for c, k, n, L in [(16, 3, 2, 256), (32, 5, 2, 512), (16, 9, 1, 1024), (32, 3, 3, 256), (16, 7, 2, 2048), (8, 5, 3, 128)]:
    case(f"cnn1d c{c} k{k} n{n} L{L}", lambda c=c, k=k, n=n: nn.Sequential(nn.Conv1d(4, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.ReLU(), *[m for _ in range(n - 1) for m in (nn.Conv1d(c, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.ReLU())], nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c, 10)), lambda L=L: torch.randn(4, 4, L))
for c, n, k in [(16, 3, 3), (32, 4, 3), (16, 3, 5)]:
    case(f"tcn dilated c{c} n{n} k{k}", lambda c=c, n=n, k=k: nn.Sequential(nn.Conv1d(4, c, 1), *[m for i in range(n) for m in (nn.Conv1d(c, c, k, padding=(k - 1) * 2 ** i // 2 * 2 // 2 * 1, dilation=2 ** i), nn.ReLU())], nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c, 10)) if False else nn.Sequential(nn.Conv1d(4, c, 1), *[m for i in range(n) for m in (nn.Conv1d(c, c, k, padding=2 ** i * (k // 2), dilation=2 ** i), nn.ReLU())], nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c, 10)), lambda: torch.randn(4, 4, 256))
class Rec(nn.Module):
    def __init__(s, kind, h, layers, bi): super().__init__(); s.r = getattr(nn, kind)(16, h, layers, batch_first=True, bidirectional=bi); s.o = nn.Linear(h * (2 if bi else 1), 10)
    def forward(s, x): y, _ = s.r(x); return s.o(y[:, -1])
for kind, h, layers, bi in [("LSTM", 32, 1, False), ("LSTM", 64, 2, False), ("GRU", 32, 1, False), ("GRU", 64, 2, True), ("RNN", 32, 1, False), ("LSTM", 32, 1, True)]:
    case(f"{kind.lower()} h{h} l{layers}{' bi' if bi else ''}", lambda kind=kind, h=h, layers=layers, bi=bi: Rec(kind, h, layers, bi), lambda: torch.randn(8, 24, 16))
# 10. Transformers (16)
class Attn(nn.Module):
    def __init__(s, d, h, causal): super().__init__(); s.h, s.causal = h, causal; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
    def forward(s, x): B, T, D = x.shape; q, k, v = s.qkv(x).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4); return s.o(F.scaled_dot_product_attention(q, k, v, is_causal=s.causal).transpose(1, 2).reshape(B, T, D))
class TBlock(nn.Module):
    def __init__(s, d, h, causal, norm="ln", mlp="gelu"):
        super().__init__(); Nz = (lambda: nn.LayerNorm(d)) if norm == "ln" else (lambda: nn.RMSNorm(d)); s.n1, s.n2 = Nz(), Nz(); s.at = Attn(d, h, causal); s.mlp = mlp
        if mlp == "swiglu": s.a, s.b, s.c = nn.Linear(d, 2 * d), nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        else: s.a, s.c = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(s, x):
        x = x + s.at(s.n1(x)); y = s.n2(x)
        return x + (s.c(F.silu(s.a(y)) * s.b(y)) if s.mlp == "swiglu" else s.c(F.gelu(s.a(y)) if s.mlp == "gelu" else F.relu(s.a(y))))
class LM(nn.Module):
    def __init__(s, V, d, h, n, causal, norm, mlp): super().__init__(); s.emb = nn.Embedding(V, d); s.pos = nn.Parameter(torch.randn(1, 128, d) * .02); s.B = nn.Sequential(*[TBlock(d, h, causal, norm, mlp) for _ in range(n)]); s.n = nn.LayerNorm(d) if norm == "ln" else nn.RMSNorm(d); s.head = nn.Linear(d, V)
    def forward(s, ids): return s.head(s.n(s.B(s.emb(ids) + s.pos[:, :ids.shape[1]])))
for V, d, h, n, norm, mlp, T in [(500, 64, 4, 2, "ln", "gelu", 32), (1000, 128, 4, 2, "ln", "gelu", 32), (500, 64, 4, 4, "ln", "relu", 32), (1000, 64, 4, 2, "rms", "swiglu", 32), (500, 128, 8, 2, "rms", "swiglu", 64), (2000, 64, 2, 1, "ln", "gelu", 64), (500, 96, 6, 3, "rms", "gelu", 32), (1000, 32, 2, 2, "ln", "relu", 128)]:
    case(f"gpt V{V} d{d} h{h} n{n} {norm} {mlp}", lambda V=V, d=d, h=h, n=n, norm=norm, mlp=mlp: LM(V, d, h, n, True, norm, mlp), lambda V=V, T=T: torch.randint(0, V, (4, T)), loss="lm", nc=V)
for d, h, n, ff in [(64, 4, 2, 128), (128, 4, 2, 256), (32, 2, 3, 64)]:
    case(f"nn.TransformerEncoder d{d} n{n}", lambda d=d, h=h, n=n, ff=ff: nn.Sequential(nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, ff, 0.0, batch_first=True), n), nn.Flatten(1), nn.LazyLinear(10)) if False else nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, ff, 0.0, batch_first=True), n), lambda d=d: torch.randn(4, 24, d), loss="mse")
class ViT(nn.Module):
    def __init__(s, d, h, n, p, size=32): super().__init__(); s.pe = nn.Conv2d(3, d, p, p); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.pos = nn.Parameter(torch.randn(1, (size // p) ** 2 + 1, d) * .02); s.B = nn.Sequential(*[TBlock(d, h, False) for _ in range(n)]); s.n = nn.LayerNorm(d); s.head = nn.Linear(d, 10)
    def forward(s, x): t = s.pe(x).flatten(2).transpose(1, 2); t = torch.cat([s.cls.expand(t.shape[0], -1, -1), t], 1) + s.pos; return s.head(s.n(s.B(t))[:, 0])
for d, h, n, p in [(32, 2, 2, 8), (64, 4, 2, 8), (64, 4, 3, 4), (32, 2, 1, 4)]:
    case(f"vit d{d} h{h} n{n} p{p}", lambda d=d, h=h, n=n, p=p: ViT(d, h, n, p), img(4, 3, 32))
# 11. recsys / metric learning / misc features (12)
class Rec2(nn.Module):
    def __init__(s, users, items, d): super().__init__(); s.u = nn.Embedding(users, d); s.i = nn.Embedding(items, d); s.mlp = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x): return s.mlp(torch.cat([s.u(x[:, 0]), s.i(x[:, 1])], 1)).squeeze(1)
for u, i, d in [(1000, 500, 16), (5000, 2000, 32), (200, 100, 8)]:
    case(f"recsys mlp u{u} d{d}", lambda u=u, i=i, d=d: Rec2(u, i, d), lambda u=u, i=i: torch.stack([torch.randint(0, u, (256,)), torch.randint(0, i, (256,))], 1), loss="bce1")
class Siam(nn.Module):
    def __init__(s, c, metric): super().__init__(); s.f = nn.Sequential(*cbr(3, c, 3, 2), *cbr(c, 2 * c, 3, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2 * c, 32)); s.metric = metric
    def forward(s, x): a, b = s.f(x), s.f(x.flip(0)); return F.cosine_similarity(a, b) if s.metric == "cos" else F.normalize(a, dim=-1).mul(F.normalize(b, dim=-1)).sum(-1)
for c, metric in [(8, "cos"), (16, "cos"), (8, "norm")]:
    case(f"siamese c{c} {metric}", lambda c=c, metric=metric: Siam(c, metric), img(4, 3, 32), loss="mse1")
class SR(nn.Module):
    def __init__(s, c=16, up="ps"): super().__init__(); s.a = nn.Sequential(nn.Conv2d(3, c, 5, padding=2), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.ReLU()); s.up = up; s.b = nn.Conv2d(c, 3 * 4, 3, padding=1) if up == "ps" else nn.Conv2d(c, 3, 3, padding=1)
    def forward(s, x): y = s.b(s.a(x)); return F.pixel_shuffle(y, 2) if s.up == "ps" else F.interpolate(y, scale_factor=2, mode="bicubic" if s.up == "bicubic" else "bilinear")
for c, up in [(16, "ps"), (32, "ps"), (16, "bicubic"), (16, "bilinear")]:
    case(f"super-res c{c} {up}", lambda c=c, up=up: SR(c, up), img(2, 3, 24), loss="mse")
class Seg2(nn.Module):
    def __init__(s, d): super().__init__(); s.f = nn.Sequential(*cbr(3, 16, 3, 2), *cbr(16, 32, 3, 2)); s.aspp = nn.ModuleList([nn.Conv2d(32, 16, 3, padding=d_, dilation=d_) for d_ in (1, 2, d)]); s.out = nn.Conv2d(48, 2, 1)
    def forward(s, x): f = s.f(x); y = torch.cat([F.relu(m(f)) for m in s.aspp], 1); return F.interpolate(s.out(y), size=x.shape[-2:], mode="bilinear")
for d in (3, 4):
    case(f"deeplab-ish dilation {d}", lambda d=d: Seg2(d), img(2, 3, 48), loss="mse")
case("global-pool bigger (adaptive 3x3)", lambda: nn.Sequential(*cbr(3, 16), nn.AdaptiveAvgPool2d(3), nn.Flatten(), nn.Linear(144, 10)), img(4, 3, 24))
assert len(CASES) >= 100, len(CASES)

def loss_fn(kind, out, x, nc):
    if kind == "ce": return F.cross_entropy(out, torch.arange(out.shape[0]) % nc)
    if kind == "lm": return F.cross_entropy(out.reshape(-1, out.shape[-1]), x.reshape(-1) % nc)
    if kind == "bce": return F.binary_cross_entropy_with_logits(out, torch.ones_like(out))
    if kind == "bce1": return F.binary_cross_entropy_with_logits(out, (torch.arange(out.shape[0]) % 2).float())
    if kind == "mse1": return out.pow(2).mean()
    return out.pow(2).mean() if out.shape != x.shape else F.mse_loss(out, x)
def med(f, n=3):
    f(); ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
def train_ms(model, x, kind, nc, opt_cls):
    opt = opt_cls(model.parameters(), lr=1e-3); model.train()
    def step(): opt.zero_grad(); loss_fn(kind, model(x), x, nc).backward(); opt.step()
    return med(step)
def infer_ms(model, x):
    model.eval()
    with torch.no_grad(): return med(lambda: model(x))
start, end = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(CASES))
tot = []; bad = []
for idx in range(start, min(end, len(CASES))):
    name, mk, mkx, kind, nc = CASES[idx]
    try:
        torch.manual_seed(idx); base = mk(); x = mkx()
        pat = copy.deepcopy(base); n = everything.patch(pat)
        # correctness: eval outputs, and one set of gradients (dropout / randn make train mode random, so compare in eval; BN uses batch stats in train)
        base.eval(); pat.eval()
        with torch.no_grad():
            torch.manual_seed(7); ob = base(x); torch.manual_seed(7); op = pat(x); err = float((op - ob).abs().max() / (ob.abs().max() + 1e-6))
        base.train(); pat.train(); [m.eval() for m in list(base.modules()) + list(pat.modules()) if isinstance(m, nn.Dropout)]
        torch.manual_seed(1); lb = loss_fn(kind, base(x), x, nc); torch.manual_seed(1); lp = loss_fn(kind, pat(x), x, nc)
        base.zero_grad(); pat.zero_grad(); lb.backward(); lp.backward()
        scale = max(float(q.grad.abs().max()) for q in base.parameters() if q.grad is not None) + 1e-9
        gerr = max(float((p.grad - q.grad).abs().max()) for p, q in zip(pat.parameters(), base.parameters()) if q.grad is not None and p.grad is not None) / scale
        everything.unpatch(pat); torch.backends.mkldnn.enabled = True
        base2 = mk(); base2.load_state_dict(base.state_dict())
        torch.backends.mkldnn.enabled = True; tt = train_ms(copy.deepcopy(base2), x, kind, nc, torch.optim.AdamW); it = infer_ms(copy.deepcopy(base2), x)
        torch.backends.mkldnn.enabled = False; to = train_ms(copy.deepcopy(base2), x, kind, nc, torch.optim.AdamW); io = infer_ms(copy.deepcopy(base2), x); torch.backends.mkldnn.enabled = True
        pat2 = copy.deepcopy(base2); everything.patch(pat2)
        t0 = time.perf_counter(); pat2.train(); loss_fn(kind, pat2(x), x, nc).backward(); tune = time.perf_counter() - t0
        tp = train_ms(pat2, x, kind, nc, elem.AdamW); ip = infer_ms(pat2, x)
        glob = "off" if not torch.backends.mkldnn.enabled else "on"
        everything.unpatch(pat2); torch.backends.mkldnn.enabled = True
        sd, sb = tt / tp, min(tt, to) / tp; isd, isb = it / ip, min(it, io) / ip
        flag = "" if (err < 5e-3 and gerr < 2e-2) else "  <-- MISMATCH"
        print(f"{idx:3d} {name:40s} train {tt:7.1f}/{to:7.1f}/{tp:7.1f} {sd:4.2f}x {sb:4.2f}x | infer {it:6.1f}/{io:6.1f}/{ip:6.1f} {isd:4.2f}x {isb:4.2f}x | err {err:.0e}/{gerr:.0e} tune {tune:4.1f}s patched {n} oneDNN {glob}{flag}", flush=True)
        tot.append((sd, sb, isd, isb))
        if flag: bad.append(name)
    except Exception as e:
        print(f"{idx:3d} {name:40s} ERROR {type(e).__name__}: {str(e)[:100]}", flush=True); bad.append(name)
if tot:
    g = lambda i: math.exp(sum(math.log(t[i]) for t in tot) / len(tot))
    print(f"\nSLICE {start}-{end}: {len(tot)} ok | train geomean {g(0):.2f}x vs default, {g(1):.2f}x vs best torch setting (min {min(t[1] for t in tot):.2f}x, max {max(t[1] for t in tot):.2f}x, {sum(1 for t in tot if t[1] < 0.95)} slower than best torch) | infer geomean {g(2):.2f}x / {g(3):.2f}x | failures/mismatches: {bad}")
