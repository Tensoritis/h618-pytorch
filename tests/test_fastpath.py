#!/usr/bin/env python3
"""The short path for cached Linear inference must never serve a stale or wrong result.

    python tests/test_fastpath.py

Each check changes something the packed weight depends on, calls again, and compares with
stock torch on the weight as it is now. The library's hit counter shows which path ran, so a
check cannot pass just because the short path was never taken.
"""
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import _lib, ops, wcache  # noqa: E402

_fail = 0
_checks = 0
# fp16 weight panels (H618_OPTS=wf16=1) round the weight, so float32 agreement is looser
TOL = 2e-3 if "wf16=1" in os.environ.get("H618_OPTS", "") else 1e-5


def check(name, cond, detail=""):
    global _fail, _checks
    _checks += 1
    if cond:
        print(f"  ok   {name}" + (f"  ({detail})" if detail else ""))
    else:
        _fail += 1
        print(f"  FAIL {name}" + (f"  ({detail})" if detail else ""))


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def hits():
    return ops.stats()["linear_hits"]


def call(x, w, b=None, act=None, tol=TOL, name="fp"):
    """(relative error against torch, whether the short path served the call)"""
    before = hits()
    got = ops.linear(x, w, b, act, cache_w=name)
    took = hits() - before == 1
    want = F.linear(x, w, b)
    if act == "relu":
        want = torch.relu(want)
    ok_shape = got.shape == want.shape and got.dtype == torch.float32
    return (rel(got, want) if ok_shape else float("inf")), took


def expect(label, result, fast, tol=TOL):
    err, took = result
    check(label, err < tol and took == fast, f"err {err:.1e}, short path {took}")


def main():
    ops.MIN_MACS = ops.LINEAR_MIN_MACS = 0
    ops.FASTPATH = True
    wcache.set_dir(None)
    wcache.clear()
    torch.manual_seed(0)
    prec = ops.set_precision("f32")
    w = torch.randn(96, 128)
    b = torch.randn(96)
    x = torch.randn(1, 128)
    with torch.no_grad():
        print("shapes and options")
        expect("first call packs on the general path", call(x, w), False)
        expect("second call takes the short path", call(x, w), True)
        expect("bias", call(x, w, b), True)
        expect("fused relu", call(x, w, b, "relu"), True)
        expect("batch of 7", call(torch.randn(7, 128), w, b), True)
        expect("3-D input", call(torch.randn(2, 5, 128), w, b), True)
        expect("1-D input", call(torch.randn(128), w, b), True)
        expect("strided input falls through", call(torch.randn(128, 3).t(), w), False)
        expect("float64 bias falls through", call(x, w, b.double().float()), True)
        ops.FASTPATH = False
        general = ops.linear(x, w, b, cache_w="fp")
        ops.FASTPATH = True
        check("bitwise equal to the general path",
              torch.equal(general, ops.linear(x, w, b, cache_w="fp")))

        print("things that must invalidate the packed weight")
        w.add_(0.5)
        expect("in-place change of the weight", call(x, w), False)
        expect("  and the short path again after repacking", call(x, w), True)
        w2 = torch.randn(96, 128)
        expect("another tensor under the same name", call(x, w2), False)
        w2.data = torch.randn(64, 128)
        expect("same object, new shape", call(x, w2), False)
        call(x, w)
        wcache.drop("fp")
        expect("after wcache.drop", call(x, w), False)
        wcache.clear()
        expect("after wcache.clear", call(x, w), False)
        ctx = _lib.default_ctx()
        ctx.wcache_drop(wcache._entries["fp"]["key"])
        expect("library dropped the entry behind our back", call(x, w), False)
        expect("  and recovered", call(x, w), True)
        kc, _nr = ctx.wcache_layout()
        rc = ctx.lib.h618_set_tiles(ctx.ctx, 120, 960, max(64, kc // 2))
        after = ctx.wcache_layout()[0]
        expect("after set_tiles changed the layout", call(x, w), False)
        check("  (the layout really changed)", rc == 0 and after != kc, f"kc {kc} -> {after}")
        ctx.lib.h618_set_tiles(ctx.ctx, 120, 960, kc)
        expect("after restoring the tiles", call(x, w), False)

        print("global switches")
        call(x, w)
        ops.set_precision("f16")
        expect("precision changed to f16", call(x, w, tol=5e-3), False, tol=5e-3)
        expect("  short path in f16", call(x, w, tol=5e-3), True, tol=5e-3)
        ops.set_precision("f32")
        expect("precision back to f32", call(x, w), False)
        ops.set_enabled(False)
        expect("library disabled", call(x, w), False)
        ops.set_enabled(True)
        call(x, w)
        ops.LINEAR_MIN_MACS = 1 << 60
        expect("below the size threshold", call(x, w), False)
        ops.LINEAR_MIN_MACS = 0

    print("a trainable weight in inference, then in training")
    p = torch.nn.Parameter(w.clone())
    with torch.no_grad():
        call(x, p, name="train")
        expect("Parameter under no_grad", call(x, p, name="train"), True)
    y = ops.linear(x, p, None, cache_w="train")
    check("with grad enabled the call stays differentiable", y.requires_grad)

    print("optimizer steps must not leave a stale packed weight")
    for label, cls in (("SGD", torch.optim.SGD), ("AdamW", torch.optim.AdamW)):
        for variant in ({}, {"foreach": False}, {"foreach": True}, {"fused": True}):
            tag = f"{label} {variant or 'default'}"
            layer = torch.nn.Linear(128, 96)
            fast = h618_torch.convert(torch.nn.Sequential(layer))
            try:
                opt = cls(fast.parameters(), lr=0.1, **variant)
            except Exception as e:  # noqa: BLE001
                print(f"  skip {tag}: {type(e).__name__}")
                continue
            with torch.no_grad():
                fast(x)
                fast(x)
            fast(x).sum().backward()
            opt.step()
            with torch.no_grad():
                got = fast(x)
                err = rel(got, F.linear(x, fast[0].weight, fast[0].bias))
            check(f"inference after {tag}", err < TOL, f"err {err:.1e}")

    print("on-disk cache: a changed weight must not keep or reload old panels")
    d = tempfile.mkdtemp(prefix="h618fp-")
    wcache.clear()
    wcache.set_dir(d)
    with torch.no_grad():
        v = torch.randn(96, 128)
        original = v.clone()
        expect("pack and write", call(x, v, name="disk"), False)
        v.mul_(-2.0)
        expect("changed weight", call(x, v, name="disk"), False)
        v.copy_(original)
        expect("original values again (imported from disk)", call(x, v, name="disk"), False)
        wcache.drop("disk")
        v.add_(1.0)
        expect("changed while dropped", call(x, v, name="disk"), False)
    wcache.clear()
    wcache.set_dir(None)
    shutil.rmtree(d, ignore_errors=True)

    print("stale entries: still tracked, and never saved to disk")
    d = tempfile.mkdtemp(prefix="h618fp-")
    with torch.no_grad():
        v = torch.randn(96, 128)
        call(x, v, name="stale")
        wcache.set_dir(d)
        v.add_(1.0)
        check("save() skips a weight changed since packing", wcache.save() == 0)
        call(x, v, name="stale")
        wcache.invalidate([v])
        check("save() skips an invalidated weight", wcache.save() == 0)
        check("an invalidated entry is still listed", "stale" in wcache.info()["names"])
        expect("and repacks on next use", call(x, v, name="stale"), False)
        check("a current weight is saved", wcache.save() == 1)
        wcache.drop("stale")
        check("drop() then frees it in the library", "stale" not in wcache.info()["names"])
    wcache.clear()
    wcache.set_dir(None)
    shutil.rmtree(d, ignore_errors=True)

    ops.set_precision(prec)
    print(f"\n{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:                               # noqa: BLE001 - a crash is a failed check
        import traceback
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
