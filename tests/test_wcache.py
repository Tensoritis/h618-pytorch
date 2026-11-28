#!/usr/bin/env python3
"""Checks for the packed-weight cache: in-process reuse and on-disk reuse across processes.

    python tests/test_wcache.py

The interesting property is that a blob written by one process, when imported by another,
gives *bitwise* the same result as packing from scratch - and that a blob is rejected when
the weight, the shape, the storage precision, the tile configuration or the model stamp
changed. Everything runs on any machine (no board needed).
"""
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from h618_torch import ops, wcache  # noqa: E402

_fail = 0
_checks = 0


def check(name, cond, detail=""):
    global _fail, _checks
    _checks += 1
    if cond:
        print(f"  ok   {name}" + (f"  ({detail})" if detail else ""))
    else:
        _fail += 1
        print(f"  FAIL {name}" + (f"  ({detail})" if detail else ""))


def linear(x, w, name, precision=None):
    return ops.linear(x, w, None, cache_w=name).clone()


def main():
    ctx = wcache._lib.default_ctx()
    ops.MIN_MACS = ops.LINEAR_MIN_MACS = 0  # the checks below are about packing, not
    # dispatch: calibration on a busy machine can send these small GEMMs to torch
    d = tempfile.mkdtemp(prefix="h618wc-")
    torch.manual_seed(0)
    w = torch.randn(320, 512) + 0.0        # 320 rows: not a multiple of NR or kc
    x = torch.randn(3, 512)
    wcache.clear()
    wcache.set_dir(None)

    print("layout")
    kc, nr = ctx.wcache_layout()
    check("tile configuration reported", kc > 0 and nr > 0, f"kc={kc} nr={nr}")
    npanels = (320 + nr - 1) // nr
    kblocks = (512 + kc - 1) // kc
    check("padded size", ctx.wcache_size(320, 512) == npanels * kblocks * kc * nr,
          f"{ctx.wcache_size(320, 512)} floats")

    print("in-process")
    y_cold = linear(x, w, "a")
    export = ctx.wcache_export(wcache._key("a"), 320, 512)
    exact = ctx.wcache_size(320, 512, ops._lib.PRECISIONS["f32"])  # half under wf16=1
    check("panels exported", export is not None and export.numel() == exact)
    y_hit = linear(x, w, "a")
    check("second call reuses the panels", torch.equal(y_cold, y_hit))
    y_new = linear(x, w.clone(), "b")
    check("a copy packs separately and agrees", torch.equal(y_cold, y_new))

    print("disk round trip")
    wcache.set_dir(d, stamp="model-a")
    y_packed = linear(x, w, "c")
    check("first call packs and writes", wcache.info()["disk"]["write"] >= 1)
    check("one blob on disk", wcache.info()["files"] == 1, wcache.info()["dir"])
    wcache.clear()                                  # forget the packed panels
    y_imported = linear(x, w, "d")                  # ...the next process would import them
    check("second call imports", wcache.info()["disk"]["import"] >= 1)
    check("the blob is mapped, not copied", wcache.info()["mapped"] >= 1,
          str(wcache.info()["mapped"]))
    check("import is bitwise identical to packing", torch.equal(y_packed, y_imported))

    print("identity")
    w2 = w + 0.5                                    # a different checkpoint
    wcache.clear()
    y_changed = linear(x, w2, "e")
    check("new weights are not served from the old blob", not torch.equal(y_changed, y_imported))
    wcache.clear()
    check("...and the new blob is reused", torch.equal(y_changed, linear(x, w2, "f")))

    wcache.set_dir(d, stamp="model-b")               # same files, another model
    before = wcache.info()["disk"]["import"]
    wcache.clear()
    _ = linear(x, w, "g")
    check("another stamp does not match the blobs", wcache.info()["disk"]["import"] == before)

    wcache.set_dir(d, stamp="model-a")
    wcache.set_dir(d, strict=True)
    wcache.clear()
    y_single = linear(x, w, "h")                     # strict: hashes all of B
    check("strict mode packs and writes", wcache.info()["disk"]["write"] >= 2)
    wcache.set_dir(d, strict=False)

    print("damaged blobs")
    path = sorted(os.listdir(d))[0]
    full = os.path.join(d, path)
    good = open(full, "rb").read()
    open(full, "wb").write(good[: len(good) // 2])   # truncated: must be ignored
    wcache.clear()
    y_trunc = linear(x, w, "i")
    check("truncated blob is ignored", torch.equal(y_trunc, y_packed))
    blob = bytearray(good)
    blob[24] ^= 0xFF                                 # same size, different kc in the header
    open(full, "wb").write(bytes(blob))
    wcache.clear()
    y_badhdr = linear(x, w, "j")
    check("mismatched header is ignored", torch.equal(y_badhdr, y_packed))
    open(full, "wb").write(good)
    os.remove(full)
    wcache.clear()
    check("missing blob is packed again", torch.equal(linear(x, w, "k"), y_packed))

    print("precisions")
    wcache.clear()
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    prev = ops.get_precision()
    ops.set_precision("f16")
    try:
        y_f16 = linear(x, w, "m")
        code16 = ops._lib.PRECISIONS[ops._DT_PREC[torch.float16]]
        panels = ctx.panel_prec(code16)                 # f16 only on an FP16 FML build
        n_f32 = ctx.wcache_size(320, 512)
        n_f16 = ctx.wcache_size(320, 512, code16)
        check("the f16 blob follows the panel format",
              n_f16 == (n_f32 // 2 if panels == code16 else n_f32),
              f"panels={'f16' if panels == code16 else 'f32'} {n_f16} of {n_f32} slots")
        blob16 = ctx.wcache_export(wcache._key("m"), 320, 512)
        check("export returns exactly the panel size",
              blob16 is not None and blob16.numel() == n_f16,
              f"{0 if blob16 is None else blob16.numel()} vs {n_f16}")
        ops.set_precision("f32")
        y_f32 = linear(x, w, "n")
        check("one blob per precision", wcache.info()["files"] == 2, str(wcache.info()["disk"]))
        before = wcache.info()["disk"]["import"]
        wcache.clear()
        ops.set_precision("f16")
        y_again = linear(x, w, "o")
        ops.set_precision("f32")
        check("the f16 blob is not used for f32", wcache.info()["disk"]["import"] == before + 1)
        check("f16 result matches what was packed", torch.equal(y_again, y_f16))
        ops.set_precision("f32")
        wcache.clear()
        check("f32 import is bitwise the earlier result", torch.equal(linear(x, w, "p"), y_f32))
        rel = (y_f16 - y_f32).abs().max().item() / max(y_f32.abs().max().item(), 1e-9)
        check("f16 stays close to f32", rel < 5e-3, f"max relative diff {rel:.2e}")
    finally:
        ops.set_precision(prev)

    print("prepack")
    wcache.clear()                          # drop the mappings first: rmtree cannot delete them
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    wcache.set_dir(None)
    from h618_torch import mode                                   # noqa: PLC0415
    model = mode.convert(torch.nn.Sequential(torch.nn.Linear(512, 320),
                                             torch.nn.Linear(320, 64)))
    report = wcache.prepack(model, torch.randn(2, 512), dir=d, stamp="pp")
    nfiles = wcache.info()["files"]
    check("prepack packs the model and writes the blobs",
          report["saved"] == 2 and nfiles == 2, f"{report} files={nfiles} {os.listdir(d)}")
    wcache.clear()
    wcache.set_dir(d, stamp="pp")
    before = wcache.info()["disk"]["import"]
    with torch.no_grad():                       # FastLinear caches only outside autograd
        model(torch.randn(2, 512))
    check("the next forward adopts the prepacked blobs",
          wcache.info()["disk"]["import"] == before + 2, str(wcache.info()["disk"]))

    print("bookkeeping")
    wcache.clear()
    check("clear unmaps the adopted blobs", wcache.info()["mapped"] == 0,
          str(wcache.info()["mapped"]))
    linear(x, w, "q")
    linear(x, w, "r")
    names = wcache.info()["names"]
    check("names are listed", {"q", "r"} <= set(names), str(names))
    wcache.drop("q")
    check("drop removes one name", "q" not in wcache.info()["names"]
          and "r" in wcache.info()["names"])
    wcache.clear()
    check("clear empties memory but keeps the blobs", wcache.info()["files"] >= 1)
    wcache.set_dir(None)
    check("disk cache off", wcache.info()["dir"] is None)
    check("clearing again is harmless", (wcache.clear(), True)[1])
    shutil.rmtree(d, ignore_errors=True)

    print(f"\n{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:                               # noqa: BLE001 - a crash is a failed check
        import traceback
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
