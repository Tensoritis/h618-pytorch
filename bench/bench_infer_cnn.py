"""Inference of Conv-BN-ReLU networks: torch (oneDNN on/off) vs conv kernels vs BatchNorm folded + fused ReLU."""
import copy, os, sys, time, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import conv, infer
torch.set_num_threads(4); torch.manual_seed(0)
def cbr(i, o, k=3, s=1, g=1): return [nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
nets = {
  "vgg-ish (BN)": (nn.Sequential(*cbr(3, 32), *cbr(32, 32), nn.MaxPool2d(2), *cbr(32, 64), *cbr(64, 64), nn.MaxPool2d(2), *cbr(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10)), (1, 3, 64, 64)),
  "mobilenet-ish": (nn.Sequential(*cbr(3, 32, 3, 2), *cbr(32, 32, 3, 1, 32), *cbr(32, 64, 1), *cbr(64, 64, 3, 2, 64), *cbr(64, 128, 1), *cbr(128, 128, 3, 1, 128), *cbr(128, 128, 1),
                                  *cbr(128, 128, 3, 2, 128), *cbr(128, 256, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10)), (1, 3, 96, 96)),
}
def med(f, n=15):
    for _ in range(3): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
for name, (net, shape) in nets.items():
    for b in (1, 8):
        shp = (b,) + shape[1:]
        for m in net.modules():                         # non-trivial BN statistics
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_(0, .3); m.running_var.uniform_(.5, 1.5); m.weight.data.uniform_(.5, 1.5); m.bias.data.normal_(0, .2)
        net.eval(); x = torch.randn(*shp)
        fast = infer.fuse_inference(net); kern = copy.deepcopy(net); conv.patch(kern)
        with torch.no_grad():
            ref = net(x); e = (fast(x) - ref).abs().max().item() / max(1, ref.abs().max().item())
            res = {}
            for od in (True, False):
                torch.backends.mkldnn.enabled = od; res[od] = med(lambda: net(x))
            torch.backends.mkldnn.enabled = True
            k = med(lambda: kern(x)); f = med(lambda: fast(x))
            torch.backends.mkldnn.enabled = False; f2 = med(lambda: fast(x)); torch.backends.mkldnn.enabled = True
        best = min(res.values())
        print(f"{name:16s} b{b}: torch oneDNN {res[True]:7.1f} | off {res[False]:7.1f} | conv kernels {k:7.1f} | BN folded+fused {f:7.1f} ({fast.fused_layers} runs fused; oneDNN-off {f2:7.1f}) -> {best/min(f, f2):.2f}x  err {e:.1e}", flush=True)
