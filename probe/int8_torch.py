#!/usr/bin/env python3
"""Stock PyTorch on the same batch-of-1 Linear shapes as int8_probe.c: fp32 and dynamic INT8.

    python probe/int8_torch.py

An INT8 backend is only worth building if it beats what PyTorch already ships, so this is the
number to beat. GFLOP/s is 2*N*K per call, as in the C probes.
"""
import time
import warnings

import torch

SHAPES = [(256, 256), (1024, 1024), (2048, 2048), (4096, 1024), (1024, 4096)]


def gflops(fn, x, n, k):
    best = 0.0
    reps = int(1.5e8 / (n * k)) + 1
    for _ in range(3):
        fn(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            fn(x)
        best = max(best, 2.0 * n * k * reps / (time.perf_counter() - t0) / 1e9)
    return best


def main():
    engines = torch.backends.quantized.supported_engines
    print(f"torch {torch.__version__}  quantized engines: {engines}")
    int8 = {}
    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        for n, k in SHAPES:
            torch.manual_seed(5)
            x = torch.rand(1, k) - 0.5
            lin = torch.nn.Linear(k, n, bias=False).eval()
            with torch.no_grad():
                lin.weight.copy_(torch.rand(n, k) - 0.5)
                want = lin(x)
                print(f"threads={threads} N={n} K={k} torch-fp32 gflops={gflops(lin, x, n, k):.2f}",
                      flush=True)
                for engine in ("qnnpack", "onednn", "x86", "fbgemm"):
                    if engine not in engines:
                        continue
                    key = (engine, n, k)
                    try:
                        torch.backends.quantized.engine = engine
                        if key not in int8:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                int8[key] = torch.ao.quantization.quantize_dynamic(
                                    torch.nn.Sequential(lin), {torch.nn.Linear},
                                    dtype=torch.qint8)
                        q = int8[key]
                        err = ((q(x) - want).norm() / want.norm()).item()
                        print(f"threads={threads} N={n} K={k} torch-int8[{engine}] "
                              f"gflops={gflops(q, x, n, k):.2f} rel_err_vs_fp32={err:.1e}",
                              flush=True)
                    except Exception as exc:  # noqa: BLE001 - report and keep going
                        print(f"threads={threads} N={n} K={k} torch-int8[{engine}] "
                              f"unavailable: {type(exc).__name__}: {str(exc)[:200]}")


if __name__ == "__main__":
    main()
