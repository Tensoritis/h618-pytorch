"""Why is the same C call slower through the wrapper? Add one thing at a time around the raw call.

    PYTHONPATH=. python isolate.py          (H618_OPTS=wf16=1 for fp16 weights)

wall = whole step, c = time around the C call alone, inside = the library's own total_us.
Cases are run in a shuffled order each round, so warm-up and temperature cannot favour one.
"""
import ctypes
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

from h618_torch import _lib, ops, wcache  # noqa: E402

K = N = int(os.environ.get("ISO_N", "576"))
REPS = 300
torch.set_num_threads(4)
torch.manual_seed(0)
ctx = _lib.default_ctx()
fn = ctx.lib.h618_wcache_gemm
st = _lib.H618Stats()
x = torch.rand(1, K) - 0.5
w = torch.rand(N, K) - 0.5
fixed = torch.empty(1, N)
key = wcache.ensure(("iso", 1), w, None, True)
acc = [0.0, 0.0]


def temp():
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) // 1000
    except OSError:
        return -1


def call(out_ptr, a_ptr=None):
    t0 = time.perf_counter()
    rc = fn(ctx.ctx, key, 1, N, K, a_ptr or x.data_ptr(), K, 0, out_ptr, N, 0, 0, 0, 0)
    acc[0] += time.perf_counter() - t0
    ctx.lib.h618_get_stats(ctx.ctx, ctypes.byref(st))
    acc[1] += st.total_us * 1e-6
    assert rc == 0


def spin(us):
    end = time.perf_counter() + us * 1e-6
    while time.perf_counter() < end:
        pass


def fresh():
    out = torch.empty(1, N, dtype=torch.float32)
    call(out.data_ptr())
    return out


def with_torch_ops():
    a = x.contiguous().reshape(-1, K)
    out = torch.empty(1, N, dtype=torch.float32)
    call(out.data_ptr(), a.data_ptr())
    torch.empty(0, dtype=torch.float32)
    return out.reshape(1, N)


def with_ensure():
    wcache.ensure(("iso", 1), w, None, True)
    call(fixed.data_ptr())


real_gemm = type(ctx).wcache_gemm


def timed_method(self, *a, **k):
    t0 = time.perf_counter()
    real_gemm(self, *a, **k)
    acc[0] += time.perf_counter() - t0
    self.lib.h618_get_stats(self.ctx, ctypes.byref(st))
    acc[1] += st.total_us * 1e-6


def through_ops():
    ops.gemm(x, w, transpose_b=True, cache_b=("iso", 1), force=True)


CASES = [
    ("raw, same output buffer", lambda: call(fixed.data_ptr())),
    ("raw + new torch.empty output", fresh),
    ("raw + the wrapper's torch ops", with_torch_ops),
    ("raw + wcache.ensure", with_ensure),
    ("raw + 150 us pure python spin", lambda: (spin(150), call(fixed.data_ptr()))),
    ("raw + 500 us pure python spin", lambda: (spin(500), call(fixed.data_ptr()))),
    ("ops.gemm", through_ops),
]

for threads in (4, 1):
    ops.set_threads(threads)
    res = {n: [] for n, _ in CASES}
    for rnd in range(5):
        order = CASES[:]
        random.Random(rnd).shuffle(order)
        for name, f in order:
            type(ctx).wcache_gemm = timed_method if name == "ops.gemm" else real_gemm
            for _ in range(30):
                f()
            acc[0] = acc[1] = 0.0
            t0 = time.perf_counter()
            for _ in range(REPS):
                f()
            wall = time.perf_counter() - t0
            res[name].append((wall / REPS * 1e6, acc[0] / REPS * 1e6, acc[1] / REPS * 1e6))
        time.sleep(3)
    print(f"{K}x{N}, M=1, threads={threads}, microseconds, median of 5 shuffled rounds, end temp {temp()}C")
    for name, _ in CASES:
        wall, c, inside = (statistics.median(v[i] for v in res[name]) for i in range(3))
        print(f"  {name:34s} wall={wall:8.1f}  c={c:8.1f}  inside={inside:8.1f}  outside_c={wall - c:7.1f}",
              flush=True)
