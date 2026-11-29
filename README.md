# h618-pytorch

Faster PyTorch matrix multiplies, for inference and training, on the **Allwinner H618**
(4 x Cortex-A53, for example the Orange Pi Zero3).

A small C kernel library (`csrc/h618_neon.c`) does the math: a **12x8 micro-kernel in AArch64
assembly, chosen by timing candidates on this chip**, a thread pool, and a cache for packed
weights. The `h618_torch` package connects it to PyTorch through `ctypes`, and hands work back
to torch where torch measured faster. It is ported from my
[a733-pytorch](https://github.com/kenedii/a733-pytorch) project.

## If you used a version before 2026-11-28: two silent bugs are fixed

Neither raised an error. Please update, and rerun anything that depended on them.

1. **Training lost gradients.** Under `fast_mode()`, a matmul that needed gradients (`a @ b`,
   `mm`, `matmul`, `bmm`, `addmm`, `baddbmm`) returned the right output but passed **no
   gradient** through that matmul. `nn.Linear` and `F.linear` were not affected, so the
   training timings published here, which use them, still computed correct gradients.
2. **Inference used old weights.** After a weight changed (a training step, an in-place
   update), cached inference through `fast_mode()` or `FastLinear` kept multiplying by the
   **old** values if the shape was the same. Python noticed the change, but the C repack call
   did nothing for a key it already held.

Both now have tests that compare against stock torch (`tests/test_grad.py`,
`tests/test_fastpath.py`). The failing runs from before the fixes are in
`results/bug-gradients-before.txt` and `results/bug-stale-weights-before.txt`.

One limit remains: a weight changed through `.data` (as some EMA code does) leaves no trace the
cache can see. Call `h618_torch.release()` after doing that. Optimizer steps are covered,
including `fused=True`, which does not move PyTorch's version counter.

## Read this first: batch-of-1 and INT8

If your model can tolerate about **1.5-4.3% relative output difference**, PyTorch's own dynamic INT8 was
faster on this board than anything in this library, on every row we tested. If you need results
close to float32, this library is the faster choice, and its `wf16` option is the big win for
batch-of-1 work.

```python
# PyTorch's INT8: fastest here, least exact. Needs no part of this library.
torch.backends.quantized.engine = "onednn"
model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
```

```bash
# This library with fp16 weights: set it before the first use
H618_OPTS=wf16=1 python your_script.py
```

One session, torch 2.15.0, 4 threads, random weights, milliseconds (lower is better). `diff` is
the range of relative output difference from PyTorch fp32 across these rows.

| Model | Batch | torch fp32 | torch INT8 | h618 fp32 | h618 `wf16` |
|---|---:|---:|---:|---:|---:|
| One `Linear` 2048 to 2048 | 1 | 21.3 | **2.09** | 5.45 | 3.29 |
| One `Linear` 2048 to 2048 | 8 | 29.0 | **3.28** | 9.40 | 9.41 |
| One `Linear` 2048 to 2048 | 64 | 67.0 | **18.2** | 35.2 | 40.1 |
| MLP 784-2048-2048-1024-10 | 1 | 47.4 | **5.46** | 14.0 | 9.97 |
| MLP 784-2048-2048-1024-10 | 32 | 95.8 | **20.5** | 42.6 | 45.1 |
| Llama-like 8L d576, 1 token + 256 cached | 1 | 310 | **68.7** | 256 | 119 |
| Encoder 6L d384, seq 128 | 1 | 331 | **156** | 260 | 277 |
| ViT-Tiny/16, 224x224 | 1 | 330 | **224** | 297 | 299 |
| diff | | - | 1.5e-2 to 4.3e-2 | up to 1.2e-6 | 1.9e-4 to 7.0e-4 |

The `wf16` column ran in a second process right after the others. Whether an error is
acceptable depends on your model: these are output differences with random weights, **not**
accuracy measurements. We did not test PyTorch's INT8 layers inside `fast_mode()`.

Logs: `results/models-int8.txt` and `results/models-int8-run-wf16.txt`. The script that made
them is `bench/bench_int8.py` on the [`int8-experiment`](../../tree/int8-experiment) branch.

## `wf16`: fp16 weight storage

Cached inference weights are kept as fp16 and widened with `FCVTL` while multiplying. The input
and all sums stay fp32. It halves both the memory a cached weight takes and the bytes read from
DRAM. It is **off by default** because it rounds the weights and does not help every shape.

A separate on/off run (same speedup-over-torch method as the tables below):

| Model | Batch | `wf16` off | `wf16` on |
|---|---:|---:|---:|
| Llama-like 8L d576, 1 token + 256 cached | 1 | 1.26x | **2.64x** |
| MLP 784-2048-2048-1024-10 | 1 | 3.08x | **4.25x** |
| MLP 784-2048-2048-1024-10 | 32 | 2.18x | 2.03x |
| Encoder 6L d384, seq 128 | 1 | 1.29x | 1.17x |
| Encoder 6L d384, seq 128 | 8 | 1.65x | 1.65x |
| ViT-Tiny/16, 224x224 | 1 | 1.12x | 1.10x |

Use it for token-by-token decoding and batch-of-1 MLPs. The second session reproduced the large
gains and the small losses. Training does not use the weight cache, so `wf16` does not change
it. It needs `kc <= 1024` (the default is 256).

## Status

Measured on a real H618 board. C tests: 602 checks and 92,407 randomized checks, 0 failures
(the C library did not change since). Python tests, each with `wf16` off and on: gradients
26/26, cached inference 46/46, weight cache 32/32, cross-process 7/7. The model tables
further down come from the build before `wf16`, the shorter Python path and the two fixes.

## Python call overhead

A cached one-row multiply called through the library's Python layer took clearly longer than
the same C call. Measured on a 576-wide float32 layer: 693 us raw, 1125 us through
`ops.gemm`, so **432 us extra**:

- about **250 us** was spent outside the C call, in Python and torch bookkeeping;
- about **170 us** was the C kernel itself running slower when that code ran between calls.
  CPU cache disturbance is the likely reason, but we did not measure it directly. With `wf16`
  this part was only about 30 us.

A raw `ctypes` call from Python took only about 0.06 to 0.26 ms longer than the call from C on
a 2048-wide layer (3-10%), so `ctypes` was not the main problem. Cached inference `Linear` calls now take a short path that keeps only the checks needed
to stay correct. Same process, short path off and on, speedup over stock torch:

| Model | Batch | fp32 before | fp32 after | `wf16` before | `wf16` after |
|---|---:|---:|---:|---:|---:|
| Llama-like 8L d576, 1 token + 256 cached | 1 | 1.20x | **1.29x** | 2.56x | **2.97x** (120 to 104 ms) |
| MLP 784-2048-2048-1024-10 | 1 | 2.97x | **3.27x** | 4.84x | **5.55x** |
| MLP 784-2048-2048-1024-10 | 32 | 2.38x | 2.44x | 2.08x | 2.07x |
| Encoder 6L d384, seq 128 | 1 | 1.32x | 1.40x | 1.19x | 1.23x |
| Encoder 6L d384, seq 128 | 8 | 1.64x | 1.65x | 1.66x | 1.67x |
| ViT-Tiny/16, 224x224 | 1 | 1.14x | 1.20x | 1.11x | 1.13x |
| VAE (MLP, SiLU) | 1 | 1.70x | **1.97x** | 2.19x | **2.67x** |
| DLRM-like, 8 tables | 1 | 0.76x | 0.80x | 0.78x | 0.82x |

It saved 0.25 to 0.61 ms per `Linear` call, so it matters where calls are small and many.
**DLRM at batch 1 is still slower than stock torch**: use torch for it. PyTorch's INT8 is still
faster than this library where we compared them (68.7 ms on the Llama-like step, from the
session in the table above). `H618_FASTPATH=0` turns the short path off. Logs:
`results/python-delay.txt`, `results/fastpath-ab.txt`.

## Training

Where one MLP step went (batch 64, before this change): with the kernels the forward pass was
faster than torch (about 107 against 125-133 ms), but the backward pass was much slower (about
235 against 125 ms). Its two matmuls reached only **0.25x to 0.76x** of torch on all five
shapes tested. So torch now runs `Linear`'s backward matmuls (`H618_BACKWARD=kernels` restores
the old behaviour).

One SGD step, speedup over stock torch:

| Model | Batch | Kernels both ways (before) | Kernels forward, torch backward | `auto` |
|---|---:|---:|---:|---:|
| MLP 784-2048-2048-1024-10 | 64 | 0.83x | **1.12x** | 0.99x |
| LoRA r8 on frozen 4 x 2048 | 16 | 0.90x | **1.09x** | 1.05x |
| Encoder 6L d384, seq 128 | 8 | 0.98x | **1.19x** | 1.01x |
| VAE (MLP, SiLU) | 64 | 0.73x | 0.96x | 0.88x |
| DLRM-like, 8 tables | 256 | 0.91x | 0.93x | 0.98x |

Torch backward was faster than kernel backward on all five. The middle column is a gain on three
models and a small loss on two, and `auto` does not choose it. To try it on your model:

```bash
H618_MIN_MACS=16384 python train.py     # inside fast_mode(); compare with a run without it
```

That setting replaces both calibrated thresholds, so it also sends other large matmuls to the
kernels, where torch may be faster. Use it for the training run you measured, not everywhere.
Differences of about 5% are within the noise here. The encoder row is 3 rounds, the others 5.

**A bigger win needs no library:** in stock torch, on the MLP's 7.9 million parameters,
`fused=True` cut the optimizer step from 252 to **90 ms** for AdamW and from 89 to **57 ms**
for SGD with momentum. Plain SGD hardly changed (35 to 33 ms).

Logs: `results/training-breakdown.txt`, `results/training-ab.txt`.

## What we tried that did not make it in

We set a bar before each measurement and kept only what cleared it on the board.

| Idea | Result | Evidence |
|---|---|---|
| Mali-G31 GPU (GLES 3.1 compute) | CPU plus GPU reached at most **1.04x** the CPU alone (bar: 1.15x). One shader variant returned wrong results | [HARDWARE.md](docs/HARDWARE.md#the-gpu), `results/gpu-probe.txt` |
| Our own INT8 `Linear` | A standalone kernel test cleared the bar, but the finished feature was **slower than PyTorch's INT8 on all 8 rows** (for example 99 ms against 69 ms on the Llama-like step). Its error was lower (7.7e-3 to 2.0e-2). Kept on the [`int8-experiment`](../../tree/int8-experiment) branch | `results/int8-probe.txt`, `results/models-int8.txt` |
| 3x3 convolution through im2col | **0.26x to 0.81x** of PyTorch | `results/conv-attention-probe.txt` |
| 1x1 convolution through GEMM | 0.96x to 1.23x: too little to add | same |
| Attention through the kernels | PyTorch's `scaled_dot_product_attention` was about **3x to 25x faster** | same |

The convolution and attention rows are a Python prototype, with one library call per attention
head and operation. They show that this route does not pay, not that no C implementation could.

## The chip

| | |
|---|---|
| CPU | 4 x Cortex-A53, up to 1.416 GHz, plain Armv8.0: NEON, **no** dot-product or fp16 arithmetic |
| L2 cache | **1 MB** measured (Linux reports 256 KB, which is wrong) |
| GPU | Mali-G31, `panfrost` kernel driver bound. Measured; not used because it did not help |
| NPU | **None found**: device tree, drivers, `/dev` and datasheet |
| Test board | Orange Pi Zero3, 1 GB, DietPi (Debian 12), kernel 6.12, gcc 12.2 |

The reverse-engineering notes, including the GPU measurements and how far the "no NPU" answer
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

## Results: PyTorch models

Speedup over stock PyTorch (above 1.00x is faster). torch 2.15.0 CPU, 4 threads, `auto` mode,
random weights, 3 rounds, 25 s cooldown between rows. The "old kernel" column is the same
build with `no12=1`, run later in the same session.

Inference:

| Model | Batch | torch | h618_torch | Speedup | With the old 4x8 kernel |
|---|---:|---:|---:|---:|---:|
| MLP 784-2048-2048-1024-10 | 1 | 43.7 ms | 14.4 ms | **3.04x** | 3.03x |
| MLP 784-2048-2048-1024-10 | 32 | 97.4 ms | 41.2 ms | **2.37x** | 1.63x |
| Encoder 6L d384, seq 128 | 1 | 326.8 ms | 250.0 ms | **1.31x** | 0.98x |
| Encoder 6L d384, seq 128 | 8 | 3002.5 ms | 1810.9 ms | **1.66x** | 1.45x |
| ViT-Tiny/16, 224x224 | 1 | 334.3 ms | 294.1 ms | **1.14x** | 0.99x |
| Llama-like 8L d576, 1 token + 256 cached | 1 | 311.9 ms | 258.2 ms | **1.21x** | 1.21x |

Batch-of-1 MLP and token decoding did not change with the new kernel: they run on fewer than
12 rows, and are limited by memory.

Training step (older build, kernels in both directions; see [Training](#training) for the
current numbers):

| Model | Batch | torch | `auto` | Speedup | Forced onto the kernels (f32) |
|---|---:|---:|---:|---:|---:|
| MLP 784-2048-2048-1024-10 | 64 | 307.7 ms | 316.4 ms | 0.97x | 0.80x |
| LoRA r8 on frozen 4 x 2048 | 16 | 251.5 ms | 234.8 ms | 1.07x | 0.93x |

In that build training was not faster in any meaningful way. For general matmuls torch is still ahead
on this chip (the kernels reach 0.74x of torch at 512^3 and 0.61x at 1024^3), so `auto` leaves
them to torch.

`f16` is never the better choice here. Setting `OMP_WAIT_POLICY=PASSIVE` made no meaningful
difference. The chip reached 67 °C, above its 60 °C passive trip point, so expect some
run-to-run variation.

Logs: `results/models-inference.txt`, `results/models-inference-4x8.txt`,
`results/models-training.txt` and the matching `.json` files.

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
| `H618_OPTS` | options, for example `"wf16=1"`, `"no12=1"` or `"kc=384 nc=512"` |
| `H618_MIN_MACS` | override the calibrated size thresholds |
| `H618_BACKWARD` | who runs `Linear`'s backward matmuls: `torch` (default) or `kernels` |
| `H618_FASTPATH` | `0` turns off the short path for cached inference `Linear` |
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
| `probe/` | the chip microprobe, the feasibility probes, and the delay and training measurements |
| `results/` | raw output from the board (trimmed where noted) |
| `docs/HARDWARE.md` | hardware findings |

For testing the 12-row scheduling code under AddressSanitizer on a PC, build with
`-DH618_TEST_12X8`, which swaps the assembly for a plain C copy of the same contract.

## License

GPL-3.0, see [LICENSE](LICENSE).
