"""GEMM benchmark: torch vs the H618 kernel library, per size and precision.

    python bench/bench_gemm.py                       # 128..4096, f32/f16/bf16
    python bench/bench_gemm.py --sizes 512,1024 --reps 10
    python bench/bench_gemm.py --packed              # packed-weight steady state too

Run it on the H618 to see what the kernels are worth there, and on a PC to see how the
x86 build compares (it is single threaded and has no NEON path, so it mostly loses).
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h618_torch as at  # noqa: E402
from h618_torch import ops, wcache  # noqa: E402


def best(fn, reps=5, warmup=1):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", default="128,256,512,1024,2048")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--precisions", default="f32,f16,bf16")
    p.add_argument("--packed", action="store_true",
                   help="also measure a repeated Linear on packed weights (inference shape)")
    a = p.parse_args(argv)

    if not ops.is_enabled():
        print("h618_torch: kernel library unavailable (", at.error(), "); nothing to compare")
        return 1
    print(at.build_info())
    print(f"torch {torch.__version__}, {torch.get_num_threads()} intra-op threads, "
          f"kernels {at.stats()['lib_threads']} thread(s)\n")
    precs = a.precisions.split(",")
    print(f"{'M=N=K':>7}{'torch GF/s':>12}"
          + "".join(f"{p:>12}{'vs torch':>10}" for p in precs))

    for n in (int(s) for s in a.sizes.split(",")):
        x, w = torch.randn(n, n), torch.randn(n, n)
        ref = x.double() @ w.double()
        flop = 2 * n ** 3
        t_torch = best(lambda: x @ w, a.reps)
        row = [f"{flop / t_torch / 1e9:12.1f}"]
        for prec in precs:
            t_gemm = best(lambda: ops.gemm(x, w, precision=prec, force=True), a.reps)
            out = ops.gemm(x, w, precision=prec, force=True)
            err = ((out.double() - ref).norm() / ref.norm()).item()
            row.append(f"{flop / t_gemm / 1e9:7.1f}{'(%+.0e)' % err:>5}")
            row.append(f"{t_torch / t_gemm:9.2f}x")
        print(f"{n:>7}" + "".join(row))

    if a.packed:
        print("\npacked weights (one Linear, repeated; first call pays for the packing)")
        ctx = wcache._lib.default_ctx()
        f16code = wcache._lib.PRECISIONS["f16"]
        print(f"  {'out x in':>10}{'prec':>6}{'panels MB':>11}{'torch':>11}{'kernels':>11}"
              f"{'vs torch':>11}{'first call':>12}")
        for n, k in ((512, 512), (1024, 1024), (2048, 1024)):
            x, w = torch.randn(n, k), torch.randn(n, k)          # out_features=n, in=k
            bias = torch.randn(n)
            t_torch = best(lambda: torch.nn.functional.linear(x, w, bias), a.reps)
            for prec in precs:
                at.wcache.clear()
                code = wcache._lib.PRECISIONS[prec]
                panel = "f16" if ctx.panel_prec(code) == f16code else "f32"
                mb = ctx.wcache_size(n, k, code) * 4 / (1 << 20)

                def run():
                    return ops.gemm(x, w, bias=bias, transpose_b=True, cache_b="bench",
                                    precision=prec, force=True)

                t_first = best(run, 1, 0)                          # includes the packing
                t_hit = best(run, a.reps, 1)                        # panels already packed
                print(f"  {f'{n}x{k}':>10}{prec:>6}{mb:11.1f}{t_torch * 1e6:11.0f}"
                      f"{t_hit * 1e6:11.0f}{t_torch / t_hit:10.2f}x{t_first * 1e6:11.0f} us"
                      f"  ({panel} panels)")
                at.wcache.clear()
    return 0


if __name__ == "__main__":
    sys.exit(main())
