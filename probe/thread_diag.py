#!/usr/bin/env python3
"""The same calls as thread_diag.c from Python, with PyTorch's own thread count varied.

    PYTHONPATH=. python probe/thread_diag.py
"""
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import ops  # noqa: E402


def ms(fn, reps=200):
    for _ in range(10):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1e3


def main():
    torch.manual_seed(0)
    x = torch.randn(1, 2048)
    lin = torch.nn.Linear(2048, 2048, bias=False).eval()
    q = h618_torch.Int8Linear(lin)

    def f32():
        return ops.gemm(x, lin.weight, transpose_b=True, cache_b="diag", force=True)

    with torch.no_grad():
        for torch_threads in (1, 4):
            torch.set_num_threads(torch_threads)
            for threads in (1, 2, 4):
                ops.set_threads(threads)
                print(f"py torch_threads={torch_threads} kernel_threads={threads} "
                      f"OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY', '-')} "
                      f"int8 ms={ms(lambda: q(x)):.3f}  f32 ms={ms(f32):.3f}", flush=True)
                time.sleep(3)


if __name__ == "__main__":
    main()
