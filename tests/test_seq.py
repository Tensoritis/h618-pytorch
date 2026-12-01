import copy, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn as nn, torch.nn.functional as F
from h618_torch import seq
torch.manual_seed(0); fails = checks = 0
def close(n, a, b, rtol=1e-3, atol=1e-3):
    global fails, checks; checks += 1
    if not torch.allclose(a, b, rtol=rtol, atol=atol): fails += 1; print("FAIL", n, float((a - b).abs().max()))
for (B, C, O, L, K, s, p, d, g) in [(2, 3, 5, 17, 3, 1, 1, 1, 1), (2, 4, 6, 2500, 9, 1, 4, 1, 1), (2, 4, 6, 1500, 5, 1, 2, 1, 1), (1, 8, 8, 100, 5, 2, 2, 1, 1), (2, 4, 4, 50, 3, 1, 2, 2, 1), (2, 6, 6, 40, 3, 1, 1, 1, 3), (2, 4, 4, 2100, 9, 1, 0, 1, 1), (1, 2, 3, 9, 1, 1, 0, 1, 1)]:
    x = torch.randn(B, C, L); w = torch.randn(O, C // g, K) * .3; b = torch.randn(O)
    xa, wa, ba = (t.clone().requires_grad_() for t in (x, w, b)); xb, wb, bb = (t.clone().requires_grad_() for t in (x, w, b))
    ya, yb = seq.conv1d(xa, wa, ba, s, p, d, g), F.conv1d(xb, wb, bb, s, p, d, g); close("fwd %s" % ((B, C, O, L, K, s, p, d, g),), ya, yb)
    gw = torch.randn(*yb.shape); (ya * gw).sum().backward(); (yb * gw).sum().backward()
    close("dx", xa.grad, xb.grad); close("dw", wa.grad, wb.grad, rtol=2e-3, atol=2e-2); close("db", ba.grad, bb.grad, rtol=2e-3, atol=2e-2)
m = nn.Sequential(nn.Conv1d(4, 8, 5, padding=2), nn.ReLU(), nn.Conv1d(8, 8, 3, padding=1)); ref = copy.deepcopy(m)
checks += 1
if seq.patch(m) != 2: fails += 1; print("FAIL patch count")
x = torch.randn(2, 4, 3000); close("patched model", m(x), ref(x))
m2 = copy.deepcopy(m); checks += 1
if m2[0].forward.__self__ is not m2[0]: fails += 1; print("FAIL deepcopy")
seq.unpatch(m); checks += 1
if "forward" in m[0].__dict__: fails += 1; print("FAIL unpatch")
torch.backends.mkldnn.enabled = True; seq.conv1d(torch.randn(1, 2, 8), torch.randn(2, 2, 3)); checks += 1
if not torch.backends.mkldnn.enabled: fails += 1; print("FAIL flag restored")
print("%d checks, %d failures" % (checks, fails)); sys.exit(1 if fails else 0)
