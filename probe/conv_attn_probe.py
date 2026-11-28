#!/usr/bin/env python3
"""Would routing convolutions or attention through the kernels beat stock PyTorch?

    python probe/conv_attn_probe.py            # run from the repository root, library built

A prototype in plain Python, to decide what is worth building in properly:

  conv 1x1   move channels last, one GEMM with cached weights, move them back
  conv 3x3   F.unfold (im2col), one GEMM with cached weights, reshape
  attention  Q @ K^T, softmax, @ V on the kernels, against torch's own
             scaled_dot_product_attention

All copies and reshapes are inside the timing. Each pair alternates over several rounds so
that thermal drift hits both sides. "speedup" above 1.00x means the prototype is faster.
"""
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from h618_torch import ops  # noqa: E402


def once(fn, seconds):
    n, t0 = 0, time.perf_counter()
    while True:
        fn()
        n += 1
        el = time.perf_counter() - t0
        if el >= seconds:
            return el / n


def race(name, base, ours, rounds=3, seconds=0.4):
    want, got = base(), ours()
    err = ((got - want).abs().max() / want.abs().max()).item()
    a, b = [], []
    for _ in range(rounds):
        a.append(once(base, seconds))
        b.append(once(ours, seconds))
    ta, tb = statistics.median(a), statistics.median(b)
    flag = "" if err < 2e-3 else "  WRONG"
    print(f"{name:38s} torch {ta * 1e3:9.3f} ms   kernels {tb * 1e3:9.3f} ms   "
          f"speedup {ta / tb:5.2f}x   max_rel_diff {err:.1e}{flag}", flush=True)
    time.sleep(8)
    return not flag


def conv_case(cin, cout, size, k):
    x = torch.randn(1, cin, size, size)
    w = torch.randn(cout, cin, k, k) / (cin * k * k) ** 0.5
    wm = w.reshape(cout, -1).contiguous()
    name = f"cache-{cin}-{cout}-{size}-{k}"

    def base():
        return F.conv2d(x, w, padding=k // 2)

    def ours():
        if k == 1:
            cols = x.permute(0, 2, 3, 1).reshape(-1, cin).contiguous()
        else:
            cols = F.unfold(x, k, padding=k // 2)[0].t().contiguous()
        y = ops.gemm(cols, wm, transpose_b=True, cache_b=name, force=True)
        return y.t().reshape(1, cout, size, size).contiguous()

    return race(f"conv {k}x{k} {cin:>3}->{cout:<3} {size}x{size}", base, ours)


def attn_case(heads, qlen, klen, hd):
    q = torch.randn(1, heads, qlen, hd)
    key = torch.randn(1, heads, klen, hd)
    val = torch.randn(1, heads, klen, hd)

    def base():
        return F.scaled_dot_product_attention(q, key, val)

    def ours():
        out = torch.empty(1, heads, qlen, hd)
        for h in range(heads):
            kt = key[0, h].t().contiguous()
            scores = ops.gemm(q[0, h], kt, force=True)
            weights = ops.softmax(scores * (hd ** -0.5))
            ops.gemm(weights, val[0, h], out=out[0, h], force=True)
        return out

    kind = "decode" if qlen == 1 else "encode"
    return race(f"attention {kind} h={heads} q={qlen} kv={klen} d={hd}", base, ours)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    ops.set_threads(4)
    ok = True
    with torch.no_grad():
        print(f"torch {torch.__version__}, 4 threads")
        for args in [(64, 128, 56, 1), (256, 512, 14, 1), (512, 512, 14, 1),
                     (32, 32, 112, 3), (64, 64, 56, 3), (128, 128, 28, 3), (256, 256, 14, 3)]:
            ok &= conv_case(*args)
        for args in [(8, 128, 128, 64), (12, 197, 197, 64), (8, 512, 512, 64),
                     (8, 1, 256, 64), (8, 1, 1024, 64), (8, 1, 4096, 64)]:
            ok &= attn_case(*args)
    print("RESULT:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
