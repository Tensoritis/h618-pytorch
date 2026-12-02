import copy, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn as nn
from h618_torch import autolayer
torch.manual_seed(0); fails = checks = 0
def close(n, a, b, rtol=2e-3, atol=2e-3):
    global fails, checks; checks += 1
    if a is None or b is None or not torch.allclose(a, b, rtol=rtol, atol=atol): fails += 1; print("FAIL", n, None if a is None or b is None else float((a - b).abs().max()))
def ok(n, c):
    global fails, checks; checks += 1
    if not c: fails += 1; print("FAIL", n)
autolayer.REPS = 1
cases = [("conv3", nn.Conv2d(4, 6, 3, padding=1), (2, 4, 9, 9)), ("conv5 stride2", nn.Conv2d(4, 6, 5, 2, 2), (2, 4, 12, 11)), ("dw", nn.Conv2d(6, 6, 3, padding=1, groups=6), (2, 6, 8, 8)),
         ("grouped", nn.Conv2d(8, 8, 3, padding=1, groups=2), (2, 8, 7, 7)), ("1x1 nobias", nn.Conv2d(5, 7, 1, bias=False), (3, 5, 6, 6)), ("dilated", nn.Conv2d(3, 4, 3, padding=2, dilation=2), (2, 3, 10, 10)),
         ("conv1d", nn.Conv1d(4, 5, 5, padding=2), (2, 4, 30)), ("convT k2", nn.ConvTranspose2d(4, 3, 2, 2), (2, 4, 5, 5)), ("convT k4", nn.ConvTranspose2d(4, 3, 4, 2, 1), (2, 4, 5, 5)),
         ("convT outpad groups", nn.ConvTranspose2d(4, 4, 3, 2, 1, output_padding=1, groups=2), (2, 4, 5, 5)), ("linear", nn.Linear(7, 5), (4, 7)), ("linear 3d", nn.Linear(7, 5), (2, 3, 7)), ("linear nobias", nn.Linear(7, 5, bias=False), (4, 7))]
for name, m, shp in cases:
    ref = copy.deepcopy(m); x = torch.randn(*shp); xa = x.clone().requires_grad_(); xb = x.clone().requires_grad_()
    seq = nn.Sequential(m); autolayer.patch(seq)
    ya, yb = m(xa), ref(xb); close(name + " fwd", ya, yb); g = torch.randn(*yb.shape); (ya * g).sum().backward(); (yb * g).sum().backward()
    close(name + " dx", xa.grad, xb.grad); close(name + " dw", m.weight.grad, ref.weight.grad, rtol=5e-3, atol=5e-3)
    if m.bias is not None: close(name + " db", m.bias.grad, ref.bias.grad, rtol=5e-3, atol=5e-3)
    with torch.no_grad(): close(name + " inference", m(x), ref(x))
ok("choices recorded", len(autolayer.choices()) >= len(cases))
ok("flag restored", torch.backends.mkldnn.enabled)
net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1, groups=2), nn.Flatten(), nn.Linear(8 * 36, 4)); n = autolayer.patch(net); ok("patch count", n == 3)
net2 = copy.deepcopy(net); ok("deepcopy binding", net2[0].forward.__self__ is net2[0] and net2[0].weight is not net[0].weight)
autolayer.unpatch(net); ok("unpatch", "forward" not in net[0].__dict__)
import tempfile; p = os.path.join(tempfile.gettempdir(), "tune_test.json"); autolayer.save(p); k = len(autolayer._CHOICE); autolayer._CHOICE.clear(); autolayer.load(p); ok("save/load", len(autolayer._CHOICE) == k)
print("%d checks, %d failures" % (checks, fails)); sys.exit(1 if fails else 0)
