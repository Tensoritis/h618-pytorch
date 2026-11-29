#!/usr/bin/env python3
"""torch.inference_mode() must work, including for the very first call of a process.

    python tests/test_inference_mode.py

Inference tensors have no version counter, which the weight cache uses to notice changes.
The first call also calibrates the library, creating probe tensors wherever the caller is.
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import ops, wcache  # noqa: E402

TOL = 2e-3 if "wf16=1" in os.environ.get("H618_OPTS", "") else 1e-5
_fail = _checks = 0


def check(name, fn):
    global _fail, _checks
    _checks += 1
    try:
        got, want = fn()
        err = ((got.double() - want.double()).norm() / want.double().norm().clamp_min(1e-30)).item()
        ok, detail = got.shape == want.shape and err < TOL, f"err {err:.1e}"
    except Exception as e:                               # noqa: BLE001
        ok, detail = False, f"{type(e).__name__}: {e}"
    _fail += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name}  ({detail})")


def stock(model, x):
    with torch.inference_mode():
        return model(x).clone()


def main():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.ReLU(),
                                torch.nn.Linear(512, 512), torch.nn.GELU(),
                                torch.nn.Linear(512, 64)).eval()
    x = torch.randn(8, 256)
    want = stock(model, x)

    def fast(m=model, inp=x, **kw):
        with torch.inference_mode(), h618_torch.fast_mode(**kw):
            return m(inp).clone()

    print("first call of the process, under inference_mode (calibration happens here)")
    check("fast_mode", lambda: (fast(), want))
    check("second call", lambda: (fast(), want))
    print("calibration again, forced from inside inference_mode")
    ops.MIN_MACS = ops.LINEAR_MIN_MACS = None
    wcache.clear()
    check("fast_mode", lambda: (fast(), want))
    ops.MIN_MACS = ops.LINEAR_MIN_MACS = 0          # everything below goes to the kernels

    print("weights that are inference tensors")
    with torch.inference_mode():
        built = torch.nn.Linear(256, 512).eval()
        xi = torch.randn(8, 256)
    check("a model built inside inference_mode", lambda: (fast(built, xi), stock(built, xi)))
    with torch.inference_mode():
        w, v = torch.randn(512, 256), torch.randn(8, 256)

        def linear():
            return ops.linear(v, w, cache_w="inf"), v @ w.t()

        check("ops.linear, a weight made in inference_mode", linear)
        w.mul_(-3.0)                                  # no version counter to notice this
        check("the same weight changed in place", linear)
        check("ops.gemm with cache_b", lambda: (ops.gemm(v, w, transpose_b=True, cache_b="g",
                                                         force=True), v @ w.t()))
        w.add_(1.0)
        check("ops.gemm after another change", lambda: (ops.gemm(v, w, transpose_b=True,
                                                                 cache_b="g", force=True),
                                                        v @ w.t()))
    check("never cached", lambda: (torch.tensor(float(any(n in ("inf", "g")
                                                          for n in wcache.info()["names"]))),
                                   torch.tensor(0.0)))

    print("normal weights under inference_mode still use the cache")
    wcache.clear()
    ops.stats(reset=True)
    fast()
    check("second call", lambda: (fast(), want))
    check("took the short path", lambda: (torch.tensor(float(ops.stats()["linear_hits"] > 0)),
                                          torch.tensor(1.0)))
    with torch.no_grad():
        model[0].weight.mul_(0.5)
    check("after an in-place change", lambda: (fast(), stock(model, x)))

    print("other entry points")
    check("convert()", lambda: (stock(h618_torch.convert(copy.deepcopy(model)), x), stock(model, x)))
    with torch.inference_mode():
        a, b = torch.randn(300, 300), torch.randn(300, 300)
        check("ops.matmul", lambda: (ops.matmul(a, b), torch.mm(a, b)))
        check("F.linear in fast_mode, input and weight both new",
              lambda: (_in_mode(a, b), F.linear(a, b)))

    print(f"\n{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


def _in_mode(a, b):
    with h618_torch.fast_mode():
        return F.linear(a, b)


if __name__ == "__main__":
    sys.exit(main())
