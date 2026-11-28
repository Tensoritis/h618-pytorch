"""Packed-weight benchmark: what packing costs, and what the disk cache saves.

    python bench/bench_wcache.py                        # in-process and on-disk
    python bench/bench_wcache.py --dir /tmp/h618wc      # keep the blobs here
    python bench/bench_wcache.py --sizes 1024x4096,4096x4096 --reps 5

Four numbers matter for an inference loop on the H618:

  pack    rearranging a weight into the kernel's panel layout (paid once per process)
  copy    loading those panels from a blob into the library's own buffer (no mmap)
  adopt   mapping the blob and using the panels where they are (H618_WCACHE_DIR)
  steady  a Linear on already-packed panels - the number to compare with torch

The last section models a small decoder stack: how long the *first* token takes with a cold
cache, with a prepacked one, and at steady state.
"""
import argparse
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h618_torch as at  # noqa: E402
from h618_torch import ops, wcache  # noqa: E402

STACK = [(1024, 4096), (4096, 4096), (1024, 4096), (4096, 4096)]   # (out, in), x is 1x4096


def once(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def best(fn, reps=5, warmup=1):
    for _ in range(warmup):
        fn()
    return min(once(fn) for _ in range(reps))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", default="1024x4096,4096x4096,11008x4096", help="out x in")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--dir", default=None, help="cache directory (default: a temp one)")
    p.add_argument("--keep", action="store_true", help="do not delete the directory")
    p.add_argument("--child", nargs=2, metavar=("DIR", "OUT"),
                   help="internal: one pass with that cache directory, timing to OUT")
    a = p.parse_args(argv)

    if a.child:
        return child_main(a.child[0], a.child[1])
    if not ops.is_enabled():
        print("h618_torch: kernel library unavailable (", at.error(), "); nothing to benchmark")
        return 1
    print(at.build_info())
    shapes = [tuple(int(v) for v in s.lower().split("x")) for s in a.sizes.split(",")]

    d = a.dir or tempfile.mkdtemp(prefix="h618wc-bench-")
    need_mb = sum(n * k * 4 for n, k in shapes + STACK) / (1 << 20) * 1.2
    wcache.set_cap_mb(max(int(need_mb), 64))
    print(f"cache dir {d}, packed-weight budget {wcache.CAP_MB} MB\n")

    print(f"{'out x in':>13}{'MB':>5}{'pack':>9}{'copy':>9}{'adopt':>9}{'steady':>9}{'torch':>9}"
          f"{'blob MB':>9}")
    for n, k in shapes:
        w = torch.randn(n, k)                          # Linear weight: [out, in]
        x = torch.randn(1, k)

        # transpose_b=True is how ops.linear calls in, so pack/adopt/copy line up with steady
        wcache.set_dir(None)
        wcache.clear()
        t_pack = best(lambda: (wcache.clear(), wcache.ensure("b", w, None, True)), 1, 0)

        ctx = wcache._lib.default_ctx()                # the same panels, copied in memory
        key = wcache.ensure("b", w, None, True)
        blob = ctx.wcache_export(key, n, k)
        code = wcache._lib.PRECISIONS[ops._DT_PREC.get(w.dtype, "f32")]
        wcache.set_dir(d, stamp="bench")
        wcache.clear()
        wcache.ensure("b", w, None, True)              # first run writes the blob
        wcache.clear()
        t_adopt = best(lambda: (wcache.clear(), wcache.ensure("b", w, None, True)), a.reps, 0)
        t_copy = best(lambda: (wcache.clear(), ctx.wcache_import(key, n, k, code, True, blob)),
                      a.reps)

        t_steady = best(lambda: ops.linear(x, w, None, cache_w="b"), a.reps)
        t_torch = best(lambda: torch.nn.functional.linear(x, w), a.reps)
        blob_mb = max((os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)), default=0)
        print(f"{f'{n}x{k}':>13}{n * k * 4 / (1 << 20):5.0f}{t_pack * 1e3:8.2f}"
              f"{t_copy * 1e3:8.2f}{t_adopt * 1e3:8.2f}{t_steady * 1e3:8.2f}"
              f"{t_torch * 1e3:8.2f}{blob_mb / (1 << 20):9.1f}")
        wcache.clear()

    print("\nfour-layer pass (4 weights, 160 MB packed)")
    ws = stack_weights()
    x1 = torch.randn(1, 4096)

    def one_pass():
        for i, w in enumerate(ws):
            ops.linear(x1, w, None, cache_w=("layer", i))

    wcache.set_dir(None)
    wcache.clear()
    t_cold = once(one_pass)                            # this process, nothing cached
    t_steady = best(one_pass, a.reps, 1)
    print(f"  cold, this process         {t_cold * 1e3:8.1f} ms   (packs every weight)")
    print(f"  steady state               {t_steady * 1e3:8.1f} ms")

    # The case the disk cache is for: a *new* process, so the numbers are not polluted by
    # this one still flushing the blobs it wrote. Measured inside the child, same weights.
    d2 = tempfile.mkdtemp(prefix="h618wc-child-")
    try:
        t_empty, c_empty = child_pass(d2)
        t_warm, c_warm = child_pass(d2)
        print(f"  cold, fresh process        {t_empty * 1e3:8.1f} ms   (packs and writes blobs)")
        print(f"  warm, fresh process        {t_warm * 1e3:8.1f} ms"
              f"   ({t_empty / max(t_warm, 1e-9):.2f}x faster, adopts the blobs)")
        print(f"    cold {c_empty['disk']} mapped={c_empty['mapped']}")
        print(f"    warm {c_warm['disk']} mapped={c_warm['mapped']}")
    finally:
        import shutil
        shutil.rmtree(d2, ignore_errors=True)
    wcache.clear()
    wcache.set_dir(None)
    if not a.keep:
        import shutil
        shutil.rmtree(d, ignore_errors=True)
    return 0


def stack_weights():
    """The four weights of the model pass; the same values in every process (seed)."""
    torch.manual_seed(1234)
    return [torch.randn(n, k) for n, k in STACK]


def child_pass(d):
    """(seconds, counters) for one pass in a fresh interpreter with `d` as cache directory."""
    import json
    out = os.path.join(d, ".timing")
    cmd = [sys.executable, os.path.abspath(__file__), "--child", d, out]
    import subprocess
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(out) as f:
        got = json.load(f)
    os.remove(out)
    return float(got["seconds"]), got


def child_main(d, out):
    """One pass with a cache directory - the process a short-lived CLI would be."""
    import json
    ws = stack_weights()
    x1 = torch.randn(1, 4096)
    wcache.set_dir(d, stamp="stack")
    wcache.set_cap_mb(wcache.CAP_MB)
    t0 = time.perf_counter()
    for i, w in enumerate(ws):
        ops.linear(x1, w, None, cache_w=("layer", i))
    took = time.perf_counter() - t0
    inf = wcache.info()
    with open(out, "w") as f:
        json.dump({"seconds": took, "disk": inf["disk"], "mapped": inf["mapped"]}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
