"""The same call as delay_c.c, from Python. argv: precision, mode (notorch | torch)."""
import array
import ctypes
import importlib.util
import os
import random
import sys
import time

prec, mode = sys.argv[1], sys.argv[2]
N = K = 2048
REPS = 300
if prec == "wf16":
    os.environ["H618_OPTS"] = "wf16=1"
root = os.getcwd()


def measure(call, ctx=None):
    for _ in range(20):
        call()
    wall = inside = 0.0
    st = None
    if ctx is not None:
        st = Stats()
    for _ in range(REPS):
        t0 = time.perf_counter()
        call()
        wall += time.perf_counter() - t0
        if ctx is not None:
            ctx.lib.h618_get_stats(ctx.ctx, ctypes.byref(st))
            inside += st.total_us * 1e-6
    out = f"call_ms={wall / REPS * 1e3:.3f}"
    return out + (f" inside_ms={inside / REPS * 1e3:.3f}" if ctx is not None else "")


if mode == "notorch":
    spec = importlib.util.spec_from_file_location("h618lib", os.path.join(root, "h618_torch", "_lib.py"))
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    Stats = L.H618Stats
    ctx = L.H618(threads=4)
    ctx.lib.h618_set_wcache_mb(ctx.ctx, 256)
    random.seed(0)
    block = array.array("f", (random.random() - 0.5 for _ in range(65536)))
    w = (ctypes.c_float * (N * K))()
    for i in range(N * K // 65536):
        ctypes.memmove(ctypes.addressof(w) + i * 65536 * 4, block.buffer_info()[0], 65536 * 4)
    a = (ctypes.c_float * K)(*block[:K])
    c = (ctypes.c_float * N)()
    pa, pc = ctypes.addressof(a), ctypes.addressof(c)
    assert ctx.lib.h618_wcache_pack(ctx.ctx, 1, N, K, ctypes.addressof(w), K, 0, 1) == 0
    fn, h = ctx.lib.h618_wcache_gemm, ctx.ctx
    print("raw " + measure(lambda: fn(h, 1, 1, N, K, pa, K, 0, pc, N, 0, 0, 0, 0), ctx))
else:
    sys.path.insert(0, root)
    import torch
    import h618_torch
    from h618_torch import _lib, ops
    Stats = _lib.H618Stats
    torch.set_num_threads(4)
    torch.manual_seed(0)
    ctx = _lib.default_ctx()
    ctx.lib.h618_set_wcache_mb(ctx.ctx, 256)
    x = torch.rand(1, K) - 0.5
    lin = torch.nn.Linear(K, N, bias=False).eval()
    with torch.no_grad():
        lin.weight.copy_(torch.rand(N, K) - 0.5)
        w = lin.weight.detach()
        c = torch.empty(1, N)
        assert ctx.lib.h618_wcache_pack(ctx.ctx, 1, N, K, w.data_ptr(), K, 0, 1) == 0
        fn, h, pa, pc = ctx.lib.h618_wcache_gemm, ctx.ctx, x.data_ptr(), c.data_ptr()
        print("raw " + measure(lambda: fn(h, 1, 1, N, K, pa, K, 0, pc, N, 0, 0, 0, 0), ctx), end=" | ")
        ctx.lib.h618_wcache_clear(h)
        print("ops.gemm " + measure(lambda: ops.gemm(x, w, transpose_b=True, cache_b="d", force=True)), end=" | ")
        fast = h618_torch.convert(torch.nn.Sequential(lin))
        ops.MIN_MACS = ops.LINEAR_MIN_MACS = 0
        print("FastLinear " + measure(lambda: fast(x)))
