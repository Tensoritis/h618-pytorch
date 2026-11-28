"""Command line: python -m h618_torch {doctor,calibrate,bench,info}"""
import argparse
import sys
import time

def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m h618_torch", description=__doc__)
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("doctor", help="check the platform, the library and the kernels; run a "
                                  "self-test")
    c = sub.add_parser("calibrate", help="measure the size from which the kernels beat torch")
    c.add_argument("--precision", default="f32", help="f32, f16 or bf16")
    b = sub.add_parser("bench", help="quick torch vs kernel GEMM benchmark")
    b.add_argument("--size", type=int, default=1024)
    b.add_argument("--reps", type=int, default=5)
    sub.add_parser("info", help="library and CPU information")
    args = p.parse_args(argv)

    if args.cmd in (None, "doctor"):
        from .doctor import run
        return run()

    import torch

    from . import _lib, ops

    if args.cmd == "info":
        if not _lib.available():
            print("library unavailable:", _lib.error())
            return 1
        for k, v in _lib.default_ctx().info().items():
            print(f"{k}: {v}")
        return 0

    if args.cmd == "calibrate":
        ops.set_precision(args.precision)
        print(f"{args.precision}:")
        ops.calibrate(verbose=True)
        return 0

    if args.cmd == "bench":
        n = args.size
        a, b = torch.randn(n, n), torch.randn(n, n)
        ref = a.double() @ b.double()

        def best(fn):
            fn()
            t = float("inf")
            for _ in range(args.reps):
                t0 = time.perf_counter()
                fn()
                t = min(t, time.perf_counter() - t0)
            return t

        flop = 2 * n ** 3
        tc = best(lambda: a @ b)
        print(f"{n}^3 GEMM on torch fp32 ({torch.get_num_threads()} threads): "
              f"{flop / tc / 1e9:7.1f} GFLOPS")
        for prec in ops.PRECISIONS:
            out = ops.gemm(a, b, precision=prec, force=True)
            tn = best(lambda: ops.gemm(a, b, precision=prec, force=True))
            err = ((out.double() - ref).norm() / ref.norm()).item()
            print(f"  kernels {prec:<5}: {flop / tn / 1e9:7.1f} GFLOPS  ({tc / tn:4.2f}x torch)"
                  f"  rel err {err:.1e}")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
