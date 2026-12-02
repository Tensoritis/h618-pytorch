"""Whole training steps: torch default / torch with oneDNN off / everything.patch (after its one-time layer timing)."""
import copy, os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import h618_torch
from h618_torch import everything, elem
torch.set_num_threads(4); torch.manual_seed(0)
def cbr(i, o, k=3, s=1, g=1): return [nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
def cnn(): return nn.Sequential(*cbr(3, 32), *cbr(32, 32, 5), nn.MaxPool2d(2), *cbr(32, 64, 3, 1, 4), *cbr(64, 64), nn.MaxPool2d(2), *cbr(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))
def mobilenet(): return nn.Sequential(*cbr(3, 32, 3, 2), *cbr(32, 32, 3, 1, 32), *cbr(32, 64, 1), *cbr(64, 64, 3, 2, 64), *cbr(64, 128, 1), *cbr(128, 128, 3, 1, 128), *cbr(128, 128, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))
class UNetish(nn.Module):
    def __init__(s):
        super().__init__(); s.d1 = nn.Sequential(*cbr(3, 16)); s.d2 = nn.Sequential(nn.MaxPool2d(2), *cbr(16, 32)); s.up = nn.ConvTranspose2d(32, 16, 2, 2); s.out = nn.Sequential(*cbr(32, 16), nn.Conv2d(16, 3, 1))
    def forward(s, x): a = s.d1(x); b = s.up(s.d2(a)); return s.out(torch.cat([a, b], 1))
class Tiny(nn.Module):
    def __init__(s, V=2000, D=128):
        super().__init__(); s.emb = nn.Embedding(V, D); s.ln1 = nn.LayerNorm(D); s.qkv = nn.Linear(D, 3 * D); s.o = nn.Linear(D, D); s.ln2 = nn.LayerNorm(D); s.up = nn.Linear(D, 4 * D); s.down = nn.Linear(4 * D, D); s.act = nn.GELU(); s.head = nn.Linear(D, V); s.drop = nn.Dropout(0.1)
    def forward(s, ids):
        x = s.emb(ids); q, k, v = s.qkv(s.ln1(x)).chunk(3, -1); x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True)); x = x + s.drop(s.down(s.act(s.up(s.ln2(x))))); return s.head(x)
def mlp(): return nn.Sequential(nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 512), nn.BatchNorm1d(512), nn.Mish(), nn.Linear(512, 10))
models = [("cnn (5x5, grouped)", cnn, lambda: torch.randn(8, 3, 48, 48), 10), ("mobilenet-ish", mobilenet, lambda: torch.randn(8, 3, 64, 64), 10),
          ("unet-ish (convT)", UNetish, lambda: torch.randn(4, 3, 48, 48), None), ("tiny transformer", Tiny, lambda: torch.randint(0, 2000, (4, 64)), 2000), ("mlp (BN1d, dropout)", mlp, lambda: torch.randn(256, 256), 10)]
def step_fn(model, x, nc, opt_cls):
    opt = opt_cls(model.parameters(), lr=1e-3)
    y = torch.randint(0, nc, (x.shape[0],)) if (nc and x.dtype != torch.long) else None
    def step():
        opt.zero_grad(); out = model(x)
        if x.dtype == torch.long: loss = F.cross_entropy(out.reshape(-1, out.shape[-1]), x.reshape(-1))
        elif y is None: loss = out.pow(2).mean()
        else: loss = F.cross_entropy(out, y)
        loss.backward(); opt.step()
    return step
def med(f, n=5):
    for _ in range(2): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
for name, mk, mkx, nc in models:
    x = mkx(); base = mk(); res = {}
    res["torch"] = med(step_fn(copy.deepcopy(base), x, nc, torch.optim.AdamW))
    torch.backends.mkldnn.enabled = False; res["torch oneDNN off"] = med(step_fn(copy.deepcopy(base), x, nc, torch.optim.AdamW)); torch.backends.mkldnn.enabled = True
    m = copy.deepcopy(base); everything.patch(m); t0 = time.perf_counter(); s = step_fn(m, x, nc, elem.AdamW); s(); tune = time.perf_counter() - t0
    res["everything"] = med(s)
    best = min(res["torch"], res["torch oneDNN off"])
    print(f"{name:22s} torch {res['torch']:8.1f} | oneDNN off {res['torch oneDNN off']:8.1f} | everything {res['everything']:8.1f} (tuning {tune:4.1f}s) -> {res['torch']/res['everything']:.2f}x vs default, {best/res['everything']:.2f}x vs best torch setting", flush=True)
