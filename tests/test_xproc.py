#!/usr/bin/env python3
"""Cross-process checks for the on-disk packed-weight cache.

    python tests/test_xproc.py

Each phase is a separate interpreter, so nothing is reused unless it came out of the cache
directory: the first process packs the weight and writes the blob, the next one adopts it
(mapped, not copied), a process running under another model stamp packs its own, and every
process computes the same numbers. Runs on any machine (no board needed).
"""
import json
import os
import subprocess
import sys
import shutil
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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


def phase(d, stamp):
    """One process: point the cache at `d` under `stamp` and run one cached linear."""
    sys.path.insert(0, ROOT)
    import torch                                              # noqa: PLC0415
    from h618_torch import ops, wcache                         # noqa: PLC0415
    ops.MIN_MACS = ops.LINEAR_MIN_MACS = 0                     # pack, do not fall back to torch
    torch.manual_seed(7)
    w = torch.randn(512, 512)                                  # same content in every process
    x = torch.randn(2, 512)
    wcache.clear()
    wcache.set_dir(d, stamp=stamp)
    y = ops.linear(x, w, None, cache_w="probe").clone()
    return {"stamp": stamp, "disk": wcache.info()["disk"], "mapped": wcache.info()["mapped"],
            "files": len([p for p in os.listdir(d) if p.endswith(".wpack")]),
            "sum": round(float(y.sum()), 6)}


def run(*args):
    p = subprocess.run([sys.executable, os.path.abspath(__file__), *args],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError((p.stdout + p.stderr).strip() or f"exit {p.returncode}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    d = tempfile.mkdtemp(prefix="h618x-")
    try:
        return _main(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)        # /tmp is RAM on these boards: do not leave 2 MB per run


def _main(d):
    print("fresh processes")
    cold = run("--phase", d, "model-1")
    check("first process packs and writes a blob",
          cold["disk"]["write"] == 1 and cold["disk"]["pack"] == 1 and cold["files"] == 1,
          str(cold["disk"]))
    warm = run("--phase", d, "model-1")
    check("second process adopts it", warm["disk"]["import"] == 1 and warm["disk"]["pack"] == 0,
          str(warm["disk"]))
    check("...and maps it instead of copying", warm["mapped"] == 1)
    check("adopting reproduces the numbers", warm["sum"] == cold["sum"], str(warm["sum"]))
    other = run("--phase", d, "model-2")
    check("another stamp packs its own", other["disk"]["import"] == 0 and other["files"] == 2,
          str(other["disk"]))
    back = run("--phase", d, "model-1")
    check("the first stamp still adopts", back["disk"]["import"] == 1 and back["mapped"] == 1)
    check("every process agrees", len({cold["sum"], warm["sum"], other["sum"], back["sum"]}) == 1)
    print(f"\n{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--phase":
        print(json.dumps(phase(sys.argv[2], sys.argv[3])))
        sys.exit(0)
    try:
        sys.exit(main())
    except Exception:                               # noqa: BLE001 - a crash is a failed check
        import traceback
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
