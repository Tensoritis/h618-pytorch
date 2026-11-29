"""What does the Python wrapper around one cached Linear call cost on this board?

    PYTHONPATH=. python profile_wrap.py
"""
import cProfile
import io
import os
import pstats
import sys
import time

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import _lib, ops, wcache  # noqa: E402


def us(fn, n=3000):
    for _ in range(50):
        fn()
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        best = min(best, (time.perf_counter() - t0) / n)
    return best * 1e6


torch.set_num_threads(4)
ops.set_threads(4)
ops.MIN_MACS = ops.LINEAR_MIN_MACS = 0
with torch.no_grad():
    x = torch.rand(1, 576) - 0.5
    lin = torch.nn.Linear(576, 576, bias=False).eval()
    fast = h618_torch.convert(torch.nn.Sequential(lin))
    fast(x)
    w = lin.weight
    ctx = _lib.default_ctx()
    key = wcache.ensure(("p", 1), w, None, True)
    out = torch.empty(1, 576)
    raw_args = (ctx.ctx, key, 1, 576, 576, x.data_ptr(), 576, 0, out.data_ptr(), 576, 0, 0, 0, 0)
    fn = ctx.lib.h618_wcache_gemm
    print("pieces, microseconds per call (best of 3)")
    for name, f in [
        ("empty python call", lambda: None),
        ("raw C call 576x576 (includes the multiply)", lambda: fn(*raw_args)),
        ("wcache.ensure, cache hit", lambda: wcache.ensure(("p", 1), w, None, True)),
        ("  of which wcache._layout()", wcache._layout),
        ("  of which ctx.wcache_owner()", lambda: ctx.wcache_owner(key)),
        ("_lib.default_ctx()", _lib.default_ctx),
        ("ops._usable(x, w)", lambda: ops._usable(x, w)),
        ("ops.threshold(None, True)", lambda: ops.threshold(None, True)),
        ("torch.empty(1, 576)", lambda: torch.empty(1, 576, dtype=torch.float32)),
        ("ops._empty()", ops._empty),
        ("x.data_ptr()", x.data_ptr),
        ("ops._contig(x).reshape(-1, 576)", lambda: ops._contig(x).reshape(-1, 576)),
        ("ops.gemm cached", lambda: ops.gemm(x, w, transpose_b=True, cache_b=("p", 1))),
        ("ops.linear cached", lambda: ops.linear(x, w, None, None, cache_w=("p", 1))),
        ("FastLinear module call", lambda: fast(x)),
        ("torch nn.Linear module call", lambda: torch.nn.functional.linear(x, w)),
    ]:
        print(f"  {name:46s} {us(f):9.1f}", flush=True)
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(2000):
        fast(x)
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(16)
    print(s.getvalue())
