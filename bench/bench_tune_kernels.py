"""tune_training() on a CNN and a MobileNet-style net: does it pick the NEON kernels, and what does it report?"""
import os, sys, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import tune_training
torch.set_num_threads(4)
def dws(i, o, s): return [nn.Conv2d(i, i, 3, s, 1, groups=i), nn.BatchNorm2d(i), nn.ReLU(), nn.Conv2d(i, o, 1), nn.BatchNorm2d(o), nn.ReLU()]
nets = {
    "cnn": (nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
                          nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10)), (16, 3, 32, 32)),
    "mobilenet-ish": (nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(), *dws(32, 64, 1), *dws(64, 128, 2), *dws(128, 128, 1), *dws(128, 256, 2),
                                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10)), (8, 3, 64, 64)),
}
for name, (net, shape) in nets.items():
    x = torch.randn(*shape); y = torch.randint(0, 10, (shape[0],))
    tuned = tune_training(net, lambda m, b: F.cross_entropy(m(b[0]), b[1]), (x, y), seconds=0.4, rounds=2)
    print(f"=== {name} batch {shape}"); print(tuned.report(), flush=True)
