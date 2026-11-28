# h618-pytorch

Faster PyTorch matrix multiplies, for inference and training, on the **Allwinner H618**
(4 x Cortex-A53, for example the Orange Pi Zero3).

A small C kernel library (`csrc/h618_neon.c`) does the math: a **12x8 micro-kernel in AArch64
assembly, chosen by timing candidates on this chip**, a thread pool, and a cache for packed
weights. The `h618_torch` package connects it to PyTorch through `ctypes`, and hands work back
to torch where torch measured faster. It is ported from my
[a733-pytorch](https://github.com/kenedii/a733-pytorch) project.

## Status

| What | Tested on the H618? |
|---|---|
| C kernel library, 12x8 kernel | **Yes**: 354 checks and 92,407 randomized checks, 0 failures |
| Kernel benchmarks, 4x8 vs 12x8 | **Yes** (below) |
| PyTorch model speedups with the **12x8** kernel | **Not yet** |
| PyTorch model speedups with the previous 4x8 kernel | **Yes** (below) |
| The renamed `h618_torch` Python package in this repo | **Not yet run on the board** (imports and C bindings checked on a PC with a stand-in for torch) |

## The chip

| | |
|---|---|
| CPU | 4 x Cortex-A53, up to 1.416 GHz, plain Armv8.0: NEON, **no** dot-product or fp16 arithmetic |
| L2 cache | **1 MB** measured (Linux reports 256 KB, which is wrong) |
| GPU | Mali-G31, `panfrost` kernel driver bound. Not used by this library |
| NPU | **None found**: device tree, drivers, `/dev` and datasheet |
| Test board | Orange Pi Zero3, 1 GB, DietPi (Debian 12), kernel 6.12, gcc 12.2 |

The reverse-engineering notes, including why the GPU is unused and how far the "no NPU" answer
can be trusted, are in [docs/HARDWARE.md](docs/HARDWARE.md).

## Results: kernels

GEMM `[M, 1024] @ [1024, 1024]`, float32, GFLOP/s (higher is better). Same build, same board,
12x8 kernel switched off and on (`no12=1`). Short `--quick` runs.

| M (rows) | Weights | Threads | 4x8 | 12x8 | Speedup |
|---:|---|---:|---:|---:|---:|
| 32 | cached | 1 | 3.62 | 4.38 | 1.21x |
| 128 | cached | 1 | 3.46 | 4.48 | 1.29x |
| 32 | cached | 4 | 10.73 | 15.28 | **1.42x** |
| 128 | cached | 4 | 11.59 | 16.61 | **1.43x** |
| 32 | packed each call | 4 | 6.89 | 7.77 | 1.13x |
| 128 | packed each call | 4 | 10.12 | 12.95 | **1.28x** |

- Below 12 rows the new kernel does not apply, so M=1 and M=4 are unchanged.
- M=1 is limited by memory: this board reads about 4.5 GB/s on four cores.
- In isolation (one core, data in L1) the kernel does 7.00 GFLOP/s against 4.71 before.

All rows, including fp16 operands: [results/kernels-compare.txt](results/kernels-compare.txt).

## Results: PyTorch models (previous 4x8 kernel)

These are the newest model numbers measured on this chip. **They predate the 12x8 kernel**, so
they are a baseline and say nothing about how much it helps whole models. torch 2.15.0 CPU,
4 threads, random weights, `--quick` (2 rounds). Speedup is torch time / our time.

Inference:

| Model | Batch | torch | `auto` mode | Speedup |
|---|---:|---:|---:|---:|
| MLP 784-2048-2048-1024-10 | 1 | 47.6 ms | 14.2 ms | **3.36x** |
| MLP 784-2048-2048-1024-10 | 32 | 102.1 ms | 57.2 ms | **1.79x** |
| Encoder 6L d384, seq 128 | 8 | 3039.8 ms | 2076.9 ms | **1.46x** |
| Llama-like 8L d576, 1 token + 256 cached | 1 | 306.0 ms | 248.3 ms | **1.23x** |
| ViT-Tiny/16, 224x224 | 1 | 332.9 ms | 341.0 ms | 0.98x |
| Encoder 6L d384, seq 128 | 1 | 317.5 ms | 334.6 ms | 0.95x |

Training: there was no meaningful gain. `auto` leaves general matmuls to torch, which was
faster with that kernel (MLP 1.07x and LoRA 1.05x, close to run-to-run noise). Forcing the
kernels was slower (0.78x and 0.87x). Whether the 12x8 kernel changes this is the open question.

Log: [results/models-previous-4x8.txt](results/models-previous-4x8.txt).

## Install

On the board:

```bash
git clone https://github.com/kenedii/h618-pytorch && cd h618-pytorch
sh csrc/build.sh test        # build, then run the C tests
pip install -e .             # in a venv that has torch
python -m h618_torch doctor  # check the setup
```

On aarch64 the build targets `-mcpu=cortex-a53`. On a PC the library builds with a portable C
path, which is for development only.

## Use

```python
import h618_torch

with h618_torch.fast_mode():          # route matmuls to the kernels where they win
    y = model(x)

model = h618_torch.convert(model)     # or swap nn.Linear for FastLinear, once

h618_torch.compare(model, x, y)       # is it worth it for this model?
h618_torch.prepack(model, (x,), stamp="my-model-v1")   # pack weights ahead of time
```

`calibrate()` runs on first use and decides separately, for general matmuls and for inference
`nn.Linear`, from what size the kernels beat torch on your board.

| Setting | Meaning |
|---|---|
| `H618_THREADS` | kernel threads (default: every CPU the process may use) |
| `H618_OPTS` | tuning, for example `"no12=1"` or `"kc=384 nc=512"` |
| `H618_MIN_MACS` | override the calibrated size thresholds |
| `H618_NEON_LIB` | path to a prebuilt library |

`f32` is the default and the one to use. `f16` and `bf16` round the operands, but this chip has
no fp16 arithmetic, so the kernels still work on float32 and they are not a speed feature here.

## Benchmark your board

```bash
sh csrc/build.sh bench
csrc/bench_kernels --quick --opts "no12=1" > before.txt
csrc/bench_kernels --quick > after.txt
python3 bench/compare_kernels.py before.txt after.txt

python3 bench/bench_models.py --threads 4 --only mlp,encoder,vit,llm-decode
H618_OPTS=no12=1 python3 bench/bench_models.py --threads 4 --only mlp,encoder,vit,llm-decode
```

The board's passive thermal trips start at 60 °C, so let it cool between runs.

## Layout

| Path | Contents |
|---|---|
| `csrc/` | kernel library; `gen_kernel_a53.py` generates the assembly kernel |
| `h618_torch/` | the PyTorch package |
| `tools/` | C correctness tests and randomized stress test |
| `bench/`, `tests/` | benchmarks and Python tests |
| `probe/` | the microprobe used to reverse engineer the chip |
| `results/` | raw output from the board (trimmed where noted) |
| `docs/HARDWARE.md` | hardware findings |

For testing the 12-row scheduling code under AddressSanitizer on a PC, build with
`-DH618_TEST_12X8`, which swaps the assembly for a plain C copy of the same contract.

## License

GPL-3.0, see [LICENSE](LICENSE).
