"""Whole-model checks: every patched model must give the same outputs and gradients as the unpatched one, and train."""
import copy, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn as nn, torch.nn.functional as F
import h618_torch
from h618_torch import everything, elem, autolayer
autolayer.REPS = 1
torch.manual_seed(0); fails = checks = 0
def ok(n, c, extra=""):
    global fails, checks; checks += 1
    if not c: fails += 1; print("FAIL", n, extra)

def cnn():
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 8, 3, padding=1, groups=2), nn.Mish(),
                         nn.AvgPool2d(3, 1, 1), nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(8, 8, 5, padding=2), nn.ELU(), nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                         nn.Linear(72, 16), nn.BatchNorm1d(16), nn.Tanh(), nn.Dropout(0.0), nn.Linear(16, 4))
def mlp():
    return nn.Sequential(nn.Linear(10, 32), nn.BatchNorm1d(32), nn.LeakyReLU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 3), nn.Sigmoid())
class Tiny(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(50, 16); s.ln = nn.LayerNorm(16); s.q = nn.Linear(16, 16); s.up = nn.Linear(16, 32); s.down = nn.Linear(32, 16); s.act = nn.SiLU(); s.out = nn.Linear(16, 50)
        s.rms = nn.RMSNorm(16) if hasattr(nn, "RMSNorm") else nn.Identity()
    def forward(s, ids):
        x = s.emb(ids); x = s.ln(x); a = F.softmax(s.q(x) @ x.transpose(1, 2) / 4, -1) @ x; x = x + s.down(s.act(s.up(s.rms(a)))); return s.out(x)
cases = [("cnn", cnn, lambda: torch.randn(4, 3, 12, 12)), ("mlp", mlp, lambda: torch.randn(8, 10)), ("tiny transformer", Tiny, lambda: torch.randint(0, 50, (3, 7)))]
for name, mk, mkx in cases:
    base = mk(); pat = copy.deepcopy(base); n = everything.patch(pat); ok(name + " patched something", n > 0, n)
    x = mkx()
    for mode in ("train", "eval"):
        getattr(base, mode)(); getattr(pat, mode)()
        ya, yb = pat(x).detach(), base(x).detach(); ok("%s %s fwd" % (name, mode), torch.allclose(ya, yb, rtol=2e-3, atol=2e-3), float((ya - yb).abs().max()))
    base.train(); pat.train()
    g = torch.randn(*base(x).shape); base.zero_grad(); pat.zero_grad(); (base(x) * g).sum().backward(); (pat(x) * g).sum().backward()
    scale = max(float(q.grad.abs().max()) for q in base.parameters() if q.grad is not None)      # a bias in front of BatchNorm has a ~0 gradient, so compare against the largest one
    worst = max(float((p.grad - q.grad).abs().max()) for p, q in zip(pat.parameters(), base.parameters()) if q.grad is not None) / scale
    ok("%s grads" % name, worst < 5e-3, worst)
    dc = copy.deepcopy(pat); ok(name + " deepcopy works", torch.allclose(dc(x), pat(x), atol=1e-5))
    everything.unpatch(pat); ok(name + " unpatch", all("forward" not in m.__dict__ for m in pat.modules()))
# tuning on the first call leaves no trace: BN statistics, gradients, RNG state
bn = nn.Sequential(nn.Linear(6, 6), nn.BatchNorm1d(6), nn.Tanh()); bn.train(); ref = copy.deepcopy(bn); everything.patch(bn); x6 = torch.randn(16, 6)
torch.manual_seed(5); y1 = bn(x6); torch.manual_seed(5); y2 = ref(x6)
ok("first call leaves running stats like a normal call", torch.allclose(bn[1].running_mean, ref[1].running_mean, atol=1e-6) and int(bn[1].num_batches_tracked) == 1, (bn[1].running_mean, ref[1].running_mean))
ok("first call output equals normal output", torch.allclose(y1, y2, atol=1e-5)); ok("first call leaves no stray grads", all(p.grad is None for p in bn.parameters()))
everything.unpatch(bn); ok("global switch restored", torch.backends.mkldnn.enabled)
# training reduces the loss with patched model + our optimizer + clipping
m = mlp(); everything.patch(m); opt = elem.AdamW(m.parameters(), lr=1e-2); xs = torch.randn(64, 10); ys = (xs[:, :3] > 0).float(); first = None
for i in range(60):
    opt.zero_grad(); loss = elem.bce_with_logits(torch.logit(m(xs).clamp(1e-4, 1 - 1e-4)), ys); loss.backward(); elem.clip_grad_norm_(m.parameters(), 5.0); opt.step(); first = first if first is not None else float(loss)
ok("training reduces loss", float(loss) < first * 0.8, (first, float(loss)))
print("%d checks, %d failures" % (checks, fails)); sys.exit(1 if fails else 0)
