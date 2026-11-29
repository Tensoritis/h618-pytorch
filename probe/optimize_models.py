#!/usr/bin/env python3
"""optimize() on every model of the sweep, each in its own process.

    python probe/optimize_models.py [--int8] model:batch ...

After the search, the winner is timed again against stock PyTorch, alternating the two, so
that the reported speedup does not come from the same measurements that picked the winner.
"""
import os
import resource
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def temp():
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) // 1000
    except OSError:
        return 0


def one(key, batch, int8):
    sys.path[:0] = [ROOT, os.path.join(ROOT, "bench"), os.path.join(ROOT, "probe")]
    import torch
    from torch import nn
    import bench_models as bm
    from sweep import extra_models
    from h618_torch import optimize
    torch.set_num_threads(4)
    torch.manual_seed(0)
    extra = extra_models(torch, nn)
    build, inputs = extra[key] if key in extra else bm.CASES[key][1:3]
    model = build().eval()
    torch.manual_seed(1)
    x = inputs(batch)
    t0 = time.perf_counter()
    opt = optimize(model, x, int8=int8)
    search = time.perf_counter() - t0

    def once(fn):
        t = time.perf_counter()
        fn(*x)
        return time.perf_counter() - t

    def stock(*a):
        with torch.no_grad():
            return model(*a)
    a, b = [], []
    for _ in range(3):
        for fn, out in ((stock, a), (opt, b)):
            fn(*x)
            fn(*x)
            out += [once(fn) for _ in range(3)]
    ms_stock, ms_opt = statistics.median(a) * 1e3, statistics.median(b) * 1e3
    with torch.no_grad():
        want, got = stock(*x), opt(*x)
    want = want if torch.is_tensor(want) else want[0]
    got = got if torch.is_tensor(got) else got[0]
    diff = ((got.double() - want.double()).norm() / want.double().norm().clamp_min(1e-30)).item()
    print(opt.report())
    print(f"SUMMARY {key:15s} b{batch:<3d} {'int8' if int8 else 'f32 '} stock {ms_stock:8.2f} ms  "
          f"optimized {ms_opt:8.2f} ms  {ms_stock / ms_opt:5.2f}x  diff {diff:.1e}  "
          f"{opt.name}  (search {search:.0f} s, peak "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB)", flush=True)


def main():
    args = sys.argv[1:]
    int8 = "--int8" in args
    args = [a for a in args if a != "--int8"]
    if args and args[0] == "--one":
        return one(args[1], int(args[2]), int8)
    for spec in args:
        key, batch = spec.split(":")
        waited = time.time()
        time.sleep(3)
        while temp() > 50 and time.time() - waited < 90:
            time.sleep(3)
        cmd = [sys.executable, os.path.abspath(__file__), "--one", key, batch]
        try:
            p = subprocess.run(cmd + (["--int8"] if int8 else []), capture_output=True,
                               text=True, timeout=900)
            print(p.stdout, end="", flush=True)
            if p.returncode:
                tail = (p.stderr.strip().splitlines() or [""])[-1]
                print(f"SUMMARY {key} b{batch} FAILED exit {p.returncode}: {tail[:200]}")
        except subprocess.TimeoutExpired:
            print(f"SUMMARY {key} b{batch} FAILED: over 900 s")


if __name__ == "__main__":
    main()
