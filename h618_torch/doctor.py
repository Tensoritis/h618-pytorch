"""`python -m h618_torch doctor`: check that everything needed is in place, with fixes."""
import platform
import sys

TOL = {"f32": 1e-5, "f16": 5e-3, "bf16": 2e-2}

_results = []


def _line(status, what, detail="", fix=""):
    _results.append(status)
    marks = {"ok": " OK ", "warn": "WARN", "fail": "FAIL", "info": "info"}
    if sys.stdout.isatty():
        color = {"ok": "\033[32m", "warn": "\033[33m", "fail": "\033[31m", "info": "\033[36m"}
        mark = f"{color[status]}{marks[status]}\033[0m"
    else:
        mark = marks[status]
    print(f"[{mark}] {what}" + (f": {detail}" if detail else ""))
    if fix:
        print(f"       fix: {fix}")


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace").replace("\x00", " ").strip()
    except OSError:
        return None


def _rel_err(out, ref):
    return ((out.double() - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def run():
    """Print a report and return a process exit code (0: usable, 1: something is broken)."""
    _results.clear()
    print("h618_torch doctor\n")
    import torch

    from . import _lib, ops

    # --- platform ---------------------------------------------------------------------------
    mach = platform.machine()
    compat = _read("/proc/device-tree/compatible") or ""
    cpuinfo = _read("/proc/cpuinfo") or ""
    flags = next((ln.split(":", 1)[1].split() for ln in cpuinfo.splitlines()
                  if ln.startswith("Features")), [])
    if "aarch64" not in mach.lower() and "arm64" not in mach.lower():
        _line("info", "CPU architecture", mach,
              "not an H618: the portable kernels still run (and are tested) here")
    elif "h618" in compat.lower() or "h616" in compat.lower():
        _line("ok", "SoC", "Allwinner H616/H618")
    else:
        _line("warn", "SoC", f"device tree says '{compat[:70]}'",
              "this is not an H618; the kernels run on any ARM64 CPU but were tuned for the "
              "Cortex-A53")
    _line("info", "kernel", platform.release())
    if flags:
        have = [f for f in ("neon", "asimd", "asimdhp", "asimddp", "fp16") if f in flags]
        _line("info", "ARM features", ", ".join(have) or "none of neon/asimd/asimdhp/asimddp/fp16")

    # --- library ----------------------------------------------------------------------------
    lp = _lib.library_path()
    if lp:
        _line("ok", "kernel library", lp)
    else:
        _line("fail", "kernel library", "libh618_neon not found",
              "sh csrc/build.sh   (or: pip install . / set H618_NEON_LIB)")
    try:
        info_ok = _lib.available()
    except Exception as e:  # noqa: BLE001
        info_ok = False
        _line("fail", "load the library", repr(e))
    if info_ok:
        ctx = _lib.default_ctx()
        _line("ok", "library build", _lib.build_info())
        st = ctx.stats()
        _line("info", "threads", str(st["threads"]),
              f"wcache {st['cache_entries']} entries, {st['cache_bytes'] >> 20} MiB")
    else:
        _line("fail", "load the library", str(_lib.error()))
        return _finish()

    # --- torch ------------------------------------------------------------------------------
    _line("ok", "PyTorch", f"{torch.__version__}, {torch.get_num_threads()} intra-op threads")
    if not ops._HAS_CUSTOM_OP:
        _line("warn", "torch.library.custom_op", "missing (needs torch >= 2.4)",
              "differentiable ops fall back to torch's kernels; upgrades to torch>=2.4 make "
              "the kernels usable in training")
    if torch.get_num_threads() > st["threads"]:
        _line("info", "thread budget", f"torch {torch.get_num_threads()} vs kernels {st['threads']}",
              "set both with torch.set_num_threads() and h618_torch.set_threads() (or "
              "H618_THREADS); bench/bench_models.py --threads compares counts on your board")

    # --- self test --------------------------------------------------------------------------
    torch.manual_seed(0)
    a, b = torch.randn(128, 256), torch.randn(256, 96)
    ref = a.double() @ b.double()
    for p in ("f32", "f16", "bf16"):
        try:
            out = ops.gemm(a, b, precision=p, force=True)
            err = _rel_err(out, ref)
            ok = err <= TOL[p]
            _line("ok" if ok else "fail", f"self-test gemm {p}",
                  f"rel err {err:.1e} ({out.dtype})",
                  "" if ok else "wrong results in this precision; avoid it")
        except Exception as e:  # noqa: BLE001
            _line("fail", f"self-test gemm {p}", repr(e))

    bias = torch.randn(96)
    want = torch.relu(a.double() @ b.double() + bias.double())
    try:
        out = ops.gemm(a, b, bias=bias, relu=True, force=True)
        err = _rel_err(out, want)
        _line("ok" if err <= TOL["f32"] else "fail", "self-test bias + ReLU epilogue",
              f"rel err {err:.1e}")
    except Exception as e:  # noqa: BLE001
        _line("fail", "self-test bias + ReLU epilogue", repr(e))

    try:
        w = torch.randn(96, 256)                                   # torch's Linear layout
        out = ops.matmul(a, w.t())
        err = _rel_err(out, a.double() @ w.t().double())
        _line("ok" if err <= TOL["f32"] else "fail", "self-test transpose_b", f"rel err {err:.1e}")
    except Exception as e:  # noqa: BLE001
        _line("fail", "self-test transpose_b", repr(e))

    try:
        acc = torch.zeros(128, 96)
        ops.gemm(a, b, out=acc, force=True)
        ops.gemm(a, b, out=acc, accumulate=True, force=True)
        err = _rel_err(acc, 2 * (a.double() @ b.double()))
        _line("ok" if err <= TOL["f32"] else "fail", "self-test accumulate", f"rel err {err:.1e}")
    except Exception as e:  # noqa: BLE001
        _line("fail", "self-test accumulate", repr(e))

    try:
        from . import wcache
        w = torch.randn(96, 256)
        kw = dict(transpose_b=True, cache_b="doctor", force=True)  # force: skip the size gate
        o1 = ops.gemm(a, w, bias=bias, **kw)
        o2 = ops.gemm(a, w, bias=bias, **kw)                     # second call reuses the panels
        err = _rel_err(o2, a.double() @ w.double().t() + bias.double())
        rel = _rel_err(o1, o2)
        ok = err <= TOL["f32"] and rel <= TOL["f32"] and wcache.info()["entries"] >= 1
        _line("ok" if ok else "fail", "self-test packed weights", f"rel err {err:.1e}, "
              f"cache {wcache.info()}")
        wcache.clear()
    except Exception as e:  # noqa: BLE001
        _line("fail", "self-test packed weights", repr(e))

    x = torch.randn(64, 512)
    checks = [("silu", ops.silu(x), torch.nn.functional.silu(x.double())),
              ("gelu", ops.gelu(x), torch.nn.functional.gelu(x.double())),
              ("gelu tanh", ops.gelu(x, "tanh"),
               torch.nn.functional.gelu(x.double(), approximate="tanh")),
              ("relu", ops.relu(x), torch.relu(x.double())),
              ("softmax", ops.softmax(x), torch.softmax(x.double(), -1))]
    for name, got, want in checks:
        err = _rel_err(got, want)
        _line("ok" if err <= 1e-5 else "fail", f"self-test {name}", f"rel err {err:.1e}")
    wgt, bgt = torch.randn(512), torch.randn(512)
    err = _rel_err(ops.rmsnorm(x, wgt), wgt.double() * x.double()
                   / x.double().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt())
    _line("ok" if err <= 1e-5 else "fail", "self-test rmsnorm", f"rel err {err:.1e}")
    err = _rel_err(ops.layernorm(x, wgt, bgt),
                   torch.nn.functional.layer_norm(x.double(), (512,), wgt.double(), bgt.double()))
    _line("ok" if err <= 1e-5 else "fail", "self-test layernorm", f"rel err {err:.1e}")

    # --- autograd ---------------------------------------------------------------------------
    try:
        xg = torch.randn(32, 256, requires_grad=True)
        wg = torch.randn(96, 256, requires_grad=True)
        bg = torch.randn(96, requires_grad=True)
        got = ops.linear(xg, wg, bg, "silu")
        got.sum().backward()
        x2, w2, b2 = (t.detach().clone().requires_grad_() for t in (xg, wg, bg))
        torch.nn.functional.silu(torch.nn.functional.linear(x2, w2, b2)).sum().backward()
        errs = [_rel_err(g, r) for g, r in ((xg.grad, x2.grad), (wg.grad, w2.grad),
                                            (bg.grad, b2.grad))]
        ok = max(errs) <= 1e-4
        _line("ok" if ok else "fail", "self-test autograd linear+silu",
              "grad rel err " + ", ".join(f"{e:.1e}" for e in errs),
              "" if ok else "gradients will be wrong; train with fast_mode(eltwise=False)")
    except Exception as e:  # noqa: BLE001
        _line("fail", "self-test autograd linear+silu", repr(e))

    # --- system (1 GB, SD-card swap, frequency ramp) ----------------------------------------
    from . import memory
    free = memory.available()
    if free is not None:
        _line("ok" if free >> 20 >= 400 else "warn", "free memory", f"{free >> 20} MB available",
              "" if free >> 20 >= 400 else "training copies a model several times: close other "
              "programs, or use a smaller batch (tune_training skips what does not fit)")
    try:
        swaps = [l.split() for l in open("/proc/swaps").read().splitlines()[1:]]
        has_zram = any("zram" in s[0] for s in swaps)
        if swaps and not has_zram:
            _line("info", "swap", ", ".join(f"{s[0]} {int(s[2]) >> 10} MB" for s in swaps),
                  "swap on an SD card is very slow: a working set about 400 MB over RAM took over "
                  "two minutes to fill, and zram did not help on this 1 GB board (results/zram.txt). "
                  "Keep training inside RAM: tune_training skips what does not fit")
    except (OSError, IndexError, ValueError):
        pass
    try:
        gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
        cur = int(open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read()) // 1000
        top = int(open("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq").read()) // 1000
        _line("ok" if gov in ("performance",) else "info", "cpu governor",
              f"{gov} ({cur} of {top} MHz now)",
              "" if gov == "performance" else "informational: the clock can ramp up during a run, so "
              "benchmarks should include a warm-up step (switching governors did not change our results)")
    except (OSError, ValueError):
        pass

    # --- calibration ------------------------------------------------------------------------
    t, lin = ops.threshold(), ops.threshold(linear=True)
    useful = min(t, lin) < (1 << 62)
    _line("ok" if useful else "info", "calibration",
          f"matmul: {ops.describe_threshold(t)}; inference Linear: {ops.describe_threshold(lin)}")
    return _finish()


def _finish():
    fails = _results.count("fail")
    warns = _results.count("warn")
    print()
    if fails:
        print(f"{fails} problem(s) found; the broken parts fall back to plain PyTorch.")
    else:
        print("All good" + (f" ({warns} warning(s))" if warns else "")
              + ": wrap training in h618_torch.fast_mode() to use the kernels.")
    return 1 if fails else 0
