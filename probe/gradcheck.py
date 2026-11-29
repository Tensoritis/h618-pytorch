"""1. With oneDNN on and off, which gradients are closer to a float64 reference?
2. Can TORCH_MKLDNN_MATMUL_MIN_DIM be set after torch has started, and what are the
   alternatives to switching oneDNN off for the whole process?

    python gradcheck.py <repo>
"""
import copy
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path[:0] = [sys.argv[1], os.path.join(sys.argv[1], "bench")]
import bench_models as bm  # noqa: E402

torch.set_num_threads(4)


def grads(model, args, loss_fn, batch):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(2)
    loss_fn(model(*args), batch).backward()
    return torch.cat([p.grad.flatten().double() for p in model.parameters() if p.grad is not None])


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


for key, batch in (("mlp", 64), ("resnet", 4), ("lora", 4), ("cnn", 16)):
    _t, build, inputs, _i, _tb, loss_fn = bm.CASES[key]
    torch.manual_seed(0)
    model = build().train()
    torch.manual_seed(1)
    args = inputs(batch)
    wide = copy.deepcopy(model).double()
    wargs = tuple(a.double() if a.is_floating_point() else a for a in args)
    try:
        torch.set_default_dtype(torch.float64)
        ref = grads(wide, wargs, loss_fn, batch)
    except Exception as e:  # noqa: BLE001
        print(f"{key}: no float64 reference ({type(e).__name__}: {e})")
        continue
    finally:
        torch.set_default_dtype(torch.float32)
    del wide
    out = {}
    for flag in (True, False):
        torch.backends.mkldnn.enabled = flag
        out[flag] = grads(copy.deepcopy(model), args, loss_fn, batch)
    torch.backends.mkldnn.enabled = True
    print(f"grad {key:7s} b{batch:<3d} error vs float64:  oneDNN on {rel(out[True], ref):.2e}   "
          f"off {rel(out[False], ref):.2e}   on vs off {rel(out[False], out[True]):.2e}", flush=True)


def ms(fn, n=15):
    with torch.inference_mode():
        fn()
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


print("\nLinear 576 -> 2304 (ms), batch 1 and 64")
for M in (1, 64):
    x, w, b = torch.randn(M, 576), torch.randn(2304, 576), torch.randn(2304)
    on = ms(lambda: F.linear(x, w, b))
    os.environ["TORCH_MKLDNN_MATMUL_MIN_DIM"] = "1000000"
    late = ms(lambda: F.linear(x, w, b))
    os.environ.pop("TORCH_MKLDNN_MATMUL_MIN_DIM")
    torch.backends.mkldnn.enabled = False
    off = ms(lambda: F.linear(x, w, b))
    torch.backends.mkldnn.enabled = True
    viamm = ms(lambda: torch.addmm(b, x, w.t()))
    print(f"M={M:<3d} oneDNN {on:6.2f}   env var set late {late:6.2f}   oneDNN off {off:6.2f}   "
          f"torch.addmm {viamm:6.2f}")

# the cost of flipping the process-wide switch around one op
t = time.perf_counter()
for _ in range(20000):
    torch.backends.mkldnn.enabled = False
    torch.backends.mkldnn.enabled = True
print(f"one off+on flip: {(time.perf_counter() - t) / 20000 * 1e6:.1f} us")
