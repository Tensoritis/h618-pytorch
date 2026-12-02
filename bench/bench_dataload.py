"""Image loading + augmentation: classic per-sample Dataset+DataLoader vs batched torch vs h618_torch.elem3.U8Loader."""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import elem3
torch.set_num_threads(4); torch.manual_seed(0)
mean, std = (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)
class Classic(Dataset):          # what a typical torchvision pipeline does: one image at a time
    def __init__(s, x, y, crop, pad): s.x, s.y, s.crop, s.pad = x, y, crop, pad; s.m = torch.tensor(mean).view(3, 1, 1); s.s = torch.tensor(std).view(3, 1, 1)
    def __len__(s): return len(s.x)
    def __getitem__(s, i):
        im = F.pad(s.x[i], (s.pad,) * 4); H = im.shape[1]; a, b = [int(v) for v in torch.randint(0, H - s.crop + 1, (2,))]; im = im[:, a:a + s.crop, b:b + s.crop]
        if torch.rand(1) < 0.5: im = im.flip(-1)
        return (im.float() / 255 - s.m) / s.s, s.y[i]
def batched_torch(x, y, bs, crop, pad):        # whole-batch ops in torch, per-image crop loop
    order = torch.randperm(len(x)); m = torch.tensor(mean).view(1, 3, 1, 1); s = torch.tensor(std).view(1, 3, 1, 1)
    for i in range(0, len(x), bs):
        idx = order[i:i + bs]; xb = F.pad(x[idx], (pad,) * 4); H = xb.shape[2]; out = torch.empty(len(idx), 3, crop, crop, dtype=torch.uint8)
        for k in range(len(idx)):
            a, b = [int(v) for v in torch.randint(0, H - crop + 1, (2,))]; im = xb[k, :, a:a + crop, b:b + crop]; out[k] = im.flip(-1) if torch.rand(1) < 0.5 else im
        yield (out.float() / 255 - m) / s, y[idx]
def timeit(make, epochs=2):
    n = 0; t = time.perf_counter()
    for _ in range(epochs):
        for xb, yb in make(): n += len(xb)
    return n / (time.perf_counter() - t)
for (N, S, crop, pad, bs) in [(10000, 32, 32, 4, 128), (4000, 64, 56, 0, 64)]:
    x = torch.randint(0, 256, (N, 3, S, S), dtype=torch.uint8); y = torch.randint(0, 10, (N,))
    print(f"== {N} images {S}x{S} -> crop {crop}, pad {pad}, batch {bs}")
    r = {}
    r["DataLoader per-sample (workers 0)"] = timeit(lambda: DataLoader(Classic(x, y, crop, pad), batch_size=bs, shuffle=True), 1)
    r["DataLoader per-sample (workers 2)"] = timeit(lambda: DataLoader(Classic(x, y, crop, pad), batch_size=bs, shuffle=True, num_workers=2), 1)
    r["batched torch ops"] = timeit(lambda: batched_torch(x, y, bs, crop, pad))
    r["U8Loader (fused NEON)"] = timeit(lambda: elem3.U8Loader(x, y, bs, True, crop, pad, 0.5, mean, std))
    r["U8Loader + prefetch thread"] = timeit(lambda: elem3.U8Loader(x, y, bs, True, crop, pad, 0.5, mean, std, prefetch=True))
    base = r["DataLoader per-sample (workers 0)"]
    for k, v in r.items(): print(f"  {k:36s} {v:9.0f} img/s   {v/base:5.1f}x")
print("== with a training step (small CNN, batch 128, 32x32)")
x = torch.randint(0, 256, (6400, 3, 32, 32), dtype=torch.uint8); y = torch.randint(0, 10, (6400,))
net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10)); opt = torch.optim.SGD(net.parameters(), lr=0.01)
def epoch(it):
    t = time.perf_counter()
    for xb, yb in it: opt.zero_grad(); F.cross_entropy(net(xb), yb).backward(); opt.step()
    return time.perf_counter() - t
epoch(elem3.U8Loader(x[:512], y[:512], 128, True, 32, 4, 0.5, mean, std))
print(f"  epoch, DataLoader per-sample   {epoch(DataLoader(Classic(x, y, 32, 4), batch_size=128, shuffle=True)):6.2f} s")
print(f"  epoch, U8Loader                {epoch(elem3.U8Loader(x, y, 128, True, 32, 4, 0.5, mean, std)):6.2f} s")
print(f"  epoch, U8Loader + prefetch     {epoch(elem3.U8Loader(x, y, 128, True, 32, 4, 0.5, mean, std, prefetch=True)):6.2f} s")
