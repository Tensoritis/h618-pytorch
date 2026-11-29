"""Per-operation cost of oneDNN on this board: each op with the library on and off.

    python opbench.py <repo>
"""
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, sys.argv[1])
import h618_torch  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)


def ms(fn):
    with torch.inference_mode():
        ref = fn()
        ts, spent = [], 0.0
        while len(ts) < 7 or (spent < 0.4 and len(ts) < 200):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
            spent += ts[-1]
    return statistics.median(ts) * 1e3, ref


def cool():
    time.sleep(0.5)
    while max(int(open(f"/sys/class/thermal/thermal_zone{i}/temp").read()) for i in range(1)) > 52000:
        time.sleep(2)


def row(name, fn, extra=None):
    cool()
    torch.backends.mkldnn.enabled = True
    on, a = ms(fn)
    torch.backends.mkldnn.enabled = False
    off, b = ms(fn)
    torch.backends.mkldnn.enabled = True
    diff = ((a.double() - b.double()).norm() / a.double().norm()).item()
    more = ""
    for label, g in (extra or {}).items():
        t, c = ms(g)
        more += f"  {label} {t:8.2f}"
    print(f"{name:34s} on {on:8.2f}  off {off:8.2f}  off is {on / off:5.2f}x  diff {diff:.0e}{more}", flush=True)


print("== Linear: batch M, in K, out N (ms)")
for K, N in ((64, 64), (256, 256), (576, 576), (576, 2304), (2048, 2048), (4096, 1024)):
    for M in (1, 4, 16, 64, 256):
        if M * K * N > 1.2e9:
            continue
        x, w, bias = torch.randn(M, K), torch.randn(N, K), torch.randn(N)

        def kern(precision):
            def run():
                with h618_torch.fast_mode(precision=precision):
                    return F.linear(x, w, bias)
            return run

        row(f"linear M={M:<4d} {K}->{N}", lambda: F.linear(x, w, bias), {"h618": kern(None)})
print("== matmul of two fresh tensors")
for n in (64, 256, 576, 1024):
    a, b = torch.randn(n, n), torch.randn(n, n)
    row(f"mm {n}x{n}", lambda: torch.mm(a, b))
a, b = torch.randn(8, 128, 64), torch.randn(8, 64, 128)
row("matmul 8x128x64 @ 8x64x128", lambda: a @ b)
a, b = torch.randn(1, 8, 1, 64), torch.randn(1, 8, 64, 512)
row("attention row 8x1x64 @ 8x64x512", lambda: a @ b)
print("== convolution, contiguous (NCHW) and channels_last (NHWC)")
for label, cin, cout, k, size, groups in (("3x3 3->32 224", 3, 32, 3, 224, 1), ("3x3 64->64 56", 64, 64, 3, 56, 1),
                                         ("3x3 256->256 14", 256, 256, 3, 14, 1), ("1x1 128->256 28", 128, 256, 1, 28, 1),
                                         ("depthwise 3x3 128 56", 128, 128, 3, 56, 128), ("depthwise 3x3 512 14", 512, 512, 3, 14, 512),
                                         ("7x7 3->64 224 s2", 3, 64, 7, 224, 1)):
    for B in (1, 8):
        conv = torch.nn.Conv2d(cin, cout, k, 2 if "s2" in label else 1, k // 2, groups=groups).eval()
        x = torch.randn(B, cin, size, size)
        row(f"conv b{B} {label}", lambda: conv(x))
        conv_cl = conv.to(memory_format=torch.channels_last)
        xcl = x.contiguous(memory_format=torch.channels_last)
        row(f"conv b{B} {label} NHWC", lambda: conv_cl(xcl))
print("== conv1d")
for B, c, L, k in ((1, 64, 1000, 3), (8, 256, 128, 3)):
    conv = torch.nn.Conv1d(c, c, k, padding=1).eval()
    x = torch.randn(B, c, L)
    row(f"conv1d b{B} {c}ch len {L}", lambda: conv(x))
