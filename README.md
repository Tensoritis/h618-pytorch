# h618-pytorch

## PyTorch, 1.5-3x faster for training and 1.2-2x for inference on a $25 board

**Tested on an Orange Pi Zero3 with 1 GB of RAM (Allwinner H618, 4 x Cortex-A53, no dot-product or fp16 instructions).** Every number in this repo was measured on that board, against stock PyTorch on the same board.

- **Up to 2.6x faster whole training steps** (small CNN 752 -> 410 ms, MobileNet-style 319 -> 124 ms, U-Net-style 179 -> 76 ms), with one line: `everything.patch(model)`.
- **Up to 26x faster data loading and augmentation** (random crop + flip + normalize: 2,200 -> 58,000 images/s) with `U8Loader`.
- **Up to 44x faster random numbers** (`rand`, `randn`, `bernoulli`, dropout masks), **5-6x** on uint8 normalization, upsampling, BatchNorm1d, and **3-4x** on grouped, 1x1 and transposed convolutions.
- **115 different model architectures** tested for correctness and speed (CNNs, ResNets, MobileNets, U-Nets, VAEs, GANs, RNN/GRU/LSTM, transformers, MLPs, recommenders, siamese nets...). 0 wrong outputs. Training: **1.8x faster than default PyTorch on average (up to 4.7x) and never slower than PyTorch's best setting** (1.3x faster on average than that). Inference: 1.6x on average (up to 5x), but only about on par with PyTorch's best setting, because a lot of that gain is simply turning oneDNN off. See [the architecture suite](#115-architecture-suite-and-the-guard).

**How it works, in four sentences.** PyTorch's CPU kernels are tuned for big x86 and Apple chips, and on a Cortex-A53 many of them are slow or memory-bound. So this library replaces those operations with hand-written AArch64 NEON code that makes fewer passes over memory (fused ops, one pass instead of three) and uses its own thread pool and random-number generator. For layers where PyTorch's oneDNN is better, it times oneDNN, the plain-PyTorch path and the NEON kernels on your actual layer shapes and picks the fastest for each layer. Anything that is not measurably faster is left to PyTorch.

It is a small C kernel library (`csrc/`, a **12x8 micro-kernel in AArch64 assembly chosen by timing candidates on this chip**, a thread pool, a cache for packed weights) connected to PyTorch through `ctypes` in the `h618_torch` package. Everything has a plain-C fallback, so the tests also run on x86.

Quick links: [`optimize()`](#start-here-optimize) (inference),
[training](#training-any-model-tune_training), [optimizer](#training-fuse_optimizer),
[loading](#loading-models-load_model),
[common workflows](#common-workflows) (data loading, many inputs, autocast pitfalls),
[tips by model type](#by-model-type), [data loading](#data-loading-augment_u8-and-u8loader), [115-architecture suite](#115-architecture-suite-and-the-guard).

## Start here: `optimize()`

```python
from h618_torch import optimize

fast = optimize(model.eval(), [(x1,), (x2,)])   # a few real inputs, one per shape you expect
print(fast.report())                            # every option, its time and its output error
y = fast(x)
```

No single setting is fastest for every model on this chip, so `optimize()` assumes nothing. It
builds each option for **your** model, compares every output with default PyTorch, times the
ones that match, and returns the winner. It tries plain PyTorch options (oneDNN off entirely or
outside convolutions, channels_last, traced and frozen graphs, oneDNN graph fusion), this
repository's kernels, and combinations.

Measured on the board, float32, 4 threads. After the search, each winner was timed again
against default PyTorch, alternating the two:

| Model | Batch | PyTorch default | `optimize()` | Speedup | What it chose |
|---|---:|---:|---:|---:|---|
| MLP 784-2048-2048-1024-10 | 1 | 43.8 ms | 9.11 ms | **4.81x** | `onednn-off` |
| LSTM 2 x 512, seq 64 | 1 | 951 ms | 211 ms | **4.51x** | `jit-freeze+onednn-off` |
| DLRM-like, 8 tables | 64 | 30.0 ms | 6.67 ms | **4.49x** | `jit-freeze+onednn-off` |
| DLRM-like, 8 tables | 1 | 7.64 ms | 2.11 ms | **3.62x** | `jit-freeze+onednn-off` |
| Llama-like 8L d576, 1 token + 256 cached | 1 | 341 ms | 96.8 ms | **3.52x** | `onednn-off` |
| MobileNet-like, 224x224 | 1 | 384 ms | 134 ms | **2.87x** | `jit-onednn` |
| MLP 784-2048-2048-1024-10 | 64 | 141 ms | 70.6 ms | **2.00x** | `kernels` |
| ResNet-10, 32x32 | 1 | 26.8 ms | 14.0 ms | **1.92x** | `channels-last+jit-onednn` |
| VAE (MLP, SiLU) | 64 | 69.5 ms | 36.5 ms | **1.91x** | `jit-freeze` |
| `nn.TransformerEncoder` 4L d256, seq 128 | 1 | 110 ms | 60.8 ms | **1.80x** | `jit-freeze+onednn-off` |
| Llama-like 8L d576, 128-token prompt | 1 | 1001 ms | 574 ms | **1.74x** | `jit-freeze` |
| Encoder 6L d384, seq 128 | 1 | 333 ms | 197 ms | **1.69x** | `onednn-off` |
| ResNet-10, 32x32 | 16 | 246 ms | 153 ms | **1.61x** | `channels-last+jit-onednn` |
| CNN 2 conv + 2 fc, 28x28 | 1 | 6.08 ms | 3.86 ms | **1.57x** | `onednn-off` |
| ViT-Tiny/16, 224x224 | 1 | 332 ms | 223 ms | **1.49x** | `jit-freeze` |

The geometric mean is 2.4x. The relative output difference was at most 1.4e-6 on every row. The
search took 11 s to 4 minutes (the long ones are the two Llama-like cases), and the process
peaked at 289 to 774 MB including the model. These are random weights and one input shape each.
Where two options are within a few percent, another run may pick the other one. To skip the
search next time, pass `candidates=[fast.name]`. Log: `results/optimize-models.txt`.

### What protects you from a wrong answer

- An option is kept only if **every output** matches default PyTorch within `tolerance` (1e-4)
  on every input you give. With one input, a made-up second one with the same shape is checked too.
- A traced graph freezes Python control flow and often input shapes. In the test model, a raw
  trace was off by 129% on a longer sequence. `optimize()` therefore uses a trace **only for
  shapes it verified**, and runs every other shape through the best untraced option.
- A branch that depends on tensor **values** is caught only if some input takes it. Pass a
  varied set of inputs, or `trace=False` for such a model.
- Your model is not modified, global PyTorch switches are restored after every call, and models
  that give different outputs for the same input are refused.
- It is for **inference with fixed weights**. A traced or converted copy does not see later weight
  changes. The switches are process-wide, so do not call the result from several threads at once.
- Tracing uses `torch.jit`, which PyTorch has deprecated. It works in torch 2.15, the version
  tested. A later release without it would drop those options from the search.

### INT8, if you can accept the accuracy change

`optimize(model, inputs, int8=True, calibration=real_data)` also tries PyTorch's dynamic INT8
(`Linear`, LSTM) and static INT8 (convolution models, `qnnpack`). In the manual sweep, compared
with the fastest float32 option:

| Model, batch | Best stock float32 | Best INT8 | Output difference |
|---|---:|---:|---:|
| MobileNet-like, 1 | 127 ms | 60 ms (static, `qnnpack`) | 3.9e-3 |
| ResNet-10, 16 | 152 ms | 101 ms (static, `qnnpack`) | 5.8e-3 |
| LSTM, 1 | 201 ms | 79 ms (dynamic, `onednn`) | 1.4e-2 |
| MLP, 64 | 69.9 ms | 38.4 ms (dynamic, `onednn`) | 1.7e-2 |
| MLP, 1 | 8.70 ms | 5.57 ms (dynamic, `onednn`) | 1.6e-2 |
| Llama-like step, 1 | 91.3 ms | 64.0 ms (dynamic, `onednn`) | 2.0e-2 |
| Encoder, 1 | 191 ms | 151 ms (dynamic, `onednn`) | 4.3e-2 |

These are output differences with random weights, **not accuracy**. Check accuracy on your own
validation data, and calibrate static INT8 with real inputs. Static INT8 through the `onednn`
engine was **3x to 7x slower** than even default float32, so `optimize()` does not try it. DLRM got nothing
from INT8, and neither did ResNet-10 at batch 1 or ViT.

## The one-line fix: oneDNN's `Linear` is slow here

By default, PyTorch runs `nn.Linear` on this chip through oneDNN. In every one of 30 shapes we
timed (`results/opbench.txt`), turning oneDNN off made it faster, by **1.2x to 8x**. Plain
`torch.mm` and `a @ b` did not change.

```python
torch.backends.mkldnn.enabled = False      # whole process: best for Linear-heavy models
```

```bash
TORCH_MKLDNN_MATMUL_MIN_DIM=1000000000 python app.py   # Linear only; set it before Python starts
```

The first line also speeds up `nn.LSTM` (4.5x here), but **do not use it blindly on convolution
models**: depthwise convolutions in channels_last layout became up to **50x slower**, and
batched ResNet-10 1.2x slower. The environment variable leaves convolutions alone but does
nothing for `nn.LSTM`, and setting it after PyTorch has started has no effect.

**This changes how to read the rest of this page.** The speedups in the older tables below were
measured against PyTorch's default. Against PyTorch with these options, **the kernel library no
longer beats PyTorch on any whole float32 model we tested** by more than 3%:

| Model, batch | PyTorch default | oneDNN off | Best stock float32 | Best with the kernels |
|---|---:|---:|---:|---:|
| Llama-like step, 1 | 307 | 91.8 | **91.3** | 102 (`wf16`) |
| Encoder, 1 | 327 | 192 | **191** | 206 |
| `nn.TransformerEncoder`, 1 | 111 | 64.6 | **60.5** | 79.1 |
| LSTM, 1 | 911 | 201 | **201** | 202 |
| MLP, 1 | 44.1 | 8.71 | **8.70** | 8.87 (`wf16`) |
| MLP, 64 | 145 | 70.6 | 69.9 | **68.6** |
| DLRM-like, 1 | 6.93 | 3.04 | **1.78** | 4.77 |
| DLRM-like, 64 | 29.7 | 8.02 | **6.29** | 10.7 |
| VAE, 64 | 70.6 | 36.0 | **35.8** | 42.2 |
| ViT-Tiny, 1 | 328 | 216 | **216** | 242 |
| CNN, 1 | 5.93 | 3.55 | **3.55** | 4.59 |
| ResNet-10, 1 | 26.3 | 23.5 | **13.2** | 27.9 |
| ResNet-10, 16 | 240 | 288 | **152** | 247 |
| MobileNet-like, 1 | 350 | 425 | **127** | 364 |

Times are in ms (`results/sweep-combos.txt`). The kernels were not combined with traced graphs,
which cannot see their dispatch. They still win on **single large layers at small batches**: a
2048 x 2048 `Linear` took 5.2 ms at batch 4 against 17.3 ms with oneDNN off, and 10.0 against
25.4 ms at batch 16. At batch 1, oneDNN off was faster (4.0 against 5.0 ms). `optimize()` tries
them and uses them only where they win on your model.

### Settings that made no difference

`THP_MEM_ALLOC_ENABLE=1`, glibc huge pages (`glibc.malloc.hugetlb=1`), raising glibc's mmap and
trim thresholds, and `LRU_CACHE_CAPACITY=1024` each changed times by about 6% or less, in both
directions, across the sweep (`results/sweep-options.txt`). `torch.compile` could not build C++ on this image because
`Python.h` is missing. We have since installed `python3-dev` and retried: a two-layer MLP had still not
finished compiling after 13 minutes (one compile thread, 800 MB cap), so inductor is not usable on this board.
It ran only for the LSTM and `nn.TransformerEncoder`, and gave no speedup there. No ONNX Runtime
or ExecuTorch was installed, so we did not measure them.

**Thread count:** on 15 model and batch cases, with oneDNN both on and off, 1 to 3 threads were never more
than 1.05x faster than the better of the two 4-thread settings, so `optimize()` does not search
it (`results/more-threads.txt`). For some tiny models with oneDNN off, one thread was as fast
as four, which leaves cores free for other work. **Tiny models** gain from the oneDNN switch
too: small `Linear` networks at batch 1, like a control policy, ran 3.2x to 4.4x faster.
**Denormals:** `torch.set_flush_denormal(True)` made no difference; denormal inputs were already
as fast as normal ones (`results/more-denormal.txt`).

## Training: `fuse_optimizer()`

```python
from h618_torch import fuse_optimizer

opt = fuse_optimizer(torch.optim.AdamW(model.parameters(), lr=3e-4))   # SGD, Adam, AdamW, Adagrad
```

PyTorch's fused CPU optimizer step is much faster here. Optimizer step alone, default against
`fused=True`, with parameters, gradients and state all in matching layouts
(`results/more-optim.txt`):

| Parameters | SGD + momentum | Adam | AdamW |
|---|---:|---:|---:|
| 3 large layers, 12.6M | 141 to 98 ms (1.4x) | 325 to 159 ms (2.0x) | 352 to 153 ms (2.3x) |
| 200 small layers, 0.8M | 42 to 14 ms (3.0x) | 127 to 31 ms (4.0x) | 142 to 31 ms (4.5x) |

> **Do not just pass `fused=True`.** An earlier version of this page suggested it without any
> warning. With torch 2.15.0 the fused CPU kernels for all four optimizers ignore tensor
> strides ([pytorch#205497](https://github.com/pytorch/pytorch/issues/205497), open when this
> was written). If the parameter, gradient and optimizer state do not share one dense layout,
> the weights come out **silently wrong**, and a parameter that is a gappy slice of a bigger
> tensor had elements **outside it overwritten**. A realistic case: resume a `channels_last`
> checkpoint into a contiguous model. One step after that, Adam and AdamW weights differed from
> the correct ones by 11% (largest element, relative to the largest weight).
> If you trained with `fused=True` using `channels_last`, transposed or sliced parameters,
> or resumed across memory formats, check those runs. Reproducer in plain PyTorch:
> `probe/fused_layout.py`.

`fuse_optimizer()` checks every layout before every step. A parameter group is fused only when
it is safe; otherwise it takes PyTorch's ordinary path for that step. The flags are restored
afterwards, so saved checkpoints do not carry `fused=True`. It also protects an optimizer you
created with `fused=True`. `h618_torch.fused_stats(opt)` shows how often it fused and why not.
`step(closure)` is never fused. A copied or unpickled optimizer needs the call again.

### Whole training steps

Forward, backward and optimizer together, in ms (`results/train-speed.txt`). "Both" is
oneDNN off plus `fuse_optimizer()`:

| Model, batch | Optimizer | Default | oneDNN off | Both | Speedup |
|---|---|---:|---:|---:|---:|
| DLRM-like, 256 | AdamW | 313 | 252 | 162 | **1.93x** |
| DLRM-like, 256 | SGD + momentum | 218 | 140 | 115 | **1.89x** |
| MLP, 64 | AdamW | 545 | 457 | 319 | **1.71x** |
| LoRA r8 on frozen 4 x 2048, 64 | SGD + momentum | 477 | 288 | 286 | 1.67x |
| LoRA, 64 | AdamW | 463 | 299 | 292 | 1.59x |
| Encoder 6L d384, 8 | AdamW | 6676 | 4622 | 4333 | 1.54x |
| Encoder, 8 | SGD + momentum | 6344 | 4331 | 4275 | 1.48x |
| MLP, 64 | SGD + momentum | 363 | 293 | 264 | 1.38x |
| ViT-Tiny, 4 | AdamW | 3398 | 2749 | 2610 | 1.30x |
| ViT-Tiny, 4 | SGD + momentum | 3282 | 2593 | 2570 | 1.28x |
| CNN, 64 | AdamW | 313 | 290 | 270 | 1.16x |
| CNN, 64 | SGD + momentum | 297 | 273 | 267 | 1.11x |
| ResNet-10, 16 | AdamW | 1147 | 1102 | 1068 | 1.07x |
| ResNet-10, 16 | SGD + momentum | 1086 | 1065 | 1063 | 1.02x |

On top of oneDNN off, fusing added from nothing to 1.55x. It matters when the model has many
parameters compared with the work per step, as with small batches or large embedding tables,
and most with Adam and AdamW. Each configuration was measured in one run.

## Training any model: `tune_training()`

```python
from h618_torch import tune_training, fuse_optimizer

def loss_fn(model, batch):
    x, y = batch
    return torch.nn.functional.cross_entropy(model(x), y)

tuned = tune_training(model, loss_fn, next(iter(loader)))   # a real batch
print(tuned.report())

model = tuned.prepare(model)                                # memory format, in place
opt = fuse_optimizer(torch.optim.AdamW(model.parameters(), lr=3e-4))
with tuned.settings():                                      # oneDNN switch, restored after
    for batch in loader:
        batch = tuned.batch(batch)
        opt.zero_grad()
        loss_fn(model, batch).backward()
        opt.step()
```

**No one setting is best for training on this chip.** `tune_training()` runs forward and
backward on a copy of your model with oneDNN on and off and, for 2-D convolution models, in
channels_last layout. It keeps only options whose loss and gradients match default PyTorch,
and keeps the default unless another is at least 1.08x faster. Whole AdamW steps, default
against the tuned settings **plus** `fuse_optimizer()` (`results/training-tuner.txt`):

| Model, batch | Default | Tuned + fused | Speedup | What it chose |
|---|---:|---:|---:|---|
| DLRM-like, 256 | 313 ms | 141 ms | **2.23x** | oneDNN off |
| MLP, 64 | 527 ms | 305 ms | **1.73x** | oneDNN off |
| U-Net 64px, 4 | 2483 ms | 1481 ms | **1.68x** | oneDNN off, channels_last |
| U-Net 64px with ConvTranspose, 4 | 1967 ms | 1221 ms | **1.61x** | oneDNN off, channels_last |
| GRU 2 x 512, 32 | 4564 ms | 3797 ms | **1.20x** | oneDNN off |
| GRU 1 x 128, 32 | 490 ms | 409 ms | **1.20x** | oneDNN off |
| MobileNet-like 96px, 8 | 2425 ms | 2046 ms | **1.18x** | oneDNN off |
| CNN 2 conv + 2 fc, 64 | 310 ms | 274 ms | **1.13x** | oneDNN on, channels_last |
| ResNet-10, 16 | 1143 ms | 1077 ms | 1.06x | oneDNN off |
| LSTM 1 x 64 (time series), 32 | 163 ms | 162 ms | 1.01x | **kept the default** |

The last row is why it measures: oneDNN off made that small LSTM's forward and backward about
1.5x **slower**. For the 6-layer encoder (batch 8), forward plus backward went from 6215 to
4203 ms (1.48x); we have no whole-step timing for it from this run.

- Your model, its BatchNorm statistics and PyTorch's random numbers are left as they were.
- The comparison switches dropout modules off. In channels_last, dropout drops different
  (equally random) elements, so such a run does not repeat a contiguous run exactly.
- For MobileNet-like, channels_last gradients differed from default by 4e-3 to 6e-3, over the
  2e-3 limit, so it was not offered. We did not find out which result is more accurate.
- The search needs memory for an extra copy of the model, its gradients, a second copy of the
  gradients and a training step. On a 1 GB board that limits how large a model you can tune.
  It took 9 to 85 s on these models.

## Training CNNs and transformers: hand-written NEON kernels

PyTorch's own training kernels for convolution, BatchNorm, pooling and GELU are not tuned for a Cortex-A53.
`csrc/h618_conv.c`, `h618_ops.c` and `h618_train.c` add forward **and backward** kernels written in NEON
intrinsics, and `h618_torch.kernels.patch(model)` swaps them in **only for the layers where they measured
faster** than the better of torch's oneDNN and non-oneDNN paths. Everything else stays on torch.

```python
import h618_torch
h618_torch.kernels.patch(model)                          # build first: sh csrc/build.sh
loss = h618_torch.kernels.cross_entropy(model(x), y)      # fused softmax + loss + gradient, V >= 64
```

Measured on the board (4 threads, float32, ms per call, torch = the faster of oneDNN on/off):

| Kernel | Where it wins | Where it does not (so it is not used) |
|---|---|---|
| Dense 3x3 conv (12x8 NEON implicit GEMM, fwd + both backward passes) | 1.3-2.1x on small and mid-size layers (16-128 channels), stride 1 or 2 forward | deep layers (Cin*k*k > 1152, e.g. 256 channels at 14x14: 0.81x), stride-2 backward (0.5-0.94x), 1x1 conv (0.65-0.88x) |
| Depthwise 3x3 conv | 2.1-4.1x forward, 3.7-7.4x backward | 5x5 forward (0.83x) |
| BatchNorm(train)+ReLU, fused | 1.4-2.4x | eval mode |
| Max-pool 2x2 | 2.4-3.1x | other kernel sizes, ceil_mode |
| GELU (erf) | 3.0-3.2x | |
| GELU (tanh) / SiLU | 1.2-1.5x / 1.04-1.13x | |
| Global average pool | 1.6-2.0x | |
| Softmax cross-entropy (fused loss + gradient) | 1.4x for V >= 64 | V = 10 (0.9x), label smoothing / class weights |
| LayerNorm | not used: 0.93-1.04x, torch is already as fast | |

Whole training steps (SGD, batch/resolution as shown): small CNN 1.78x (b16, 32px) and 1.36x (b8, 64px);
MobileNet-style net 1.18x (b8, 64px) and 1.37x (b4, 96px). Gradients equal torch's to about 1e-7
(`tests/test_kernels.py`, 40 checks; `tools/h618_*_test.c`, 88 native checks). Raw output is in
`results/kernels-*.txt`; reproduce with `python bench/bench_conv.py`, `bench/bench_trainops.py`,
`bench/bench_conv_models.py`. `python tests/fuzz_kernels.py 500 <seed>` compares them with torch on random shapes (1,500 cases clean).

`tune_training()` now also times the kernels (options named `... h618 kernels`); if they win, `tuned.prepare(model)` patches the model for you.
Patched forwards are bound methods, so `copy.deepcopy(model)` of a patched model is safe.

### Inference for CNNs: `fuse_inference()`

```python
fast = h618_torch.infer.fuse_inference(model.eval(), example=x)   # a new model; the original is untouched
with torch.no_grad():
    y = fast(x)
```

Folds every `Conv2d -> BatchNorm2d [-> ReLU]` run (inside `nn.Sequential`) into one convolution with the
BatchNorm statistics in its weights, and runs it as one NEON kernel call with the ReLU inside the kernel. With
`example` it also times oneDNN on and off for the layers that stay on torch (1x1 convolutions etc.) and keeps the
faster. Measured against the faster of torch's two paths (ms per forward, 4 threads):

| Model | batch | torch | `fuse_inference` | speedup |
|---|---|---|---|---|
| VGG-style, BatchNorm, 64px | 1 | 30.7 | 21.4 | 1.43x |
| VGG-style, BatchNorm, 64px | 8 | 229.5 | 150.8 | 1.52x |
| MobileNet-style, 96px | 1 | 30.9 | 13.5 | 2.29x |
| MobileNet-style, 96px | 8 | 144.7 | 65.4 | 2.21x |

Outputs match the original to about 1e-7. Eval mode only (`ValueError` otherwise). Raw output:
`results/kernels-inference-cnn.txt`, reproduce with `python bench/bench_infer_cnn.py`.

Things worth knowing: the kernels run on their own thread pool / OpenMP team next to torch's, so keep
`torch.set_num_threads(4)`; they need contiguous float32 on CPU and fall back to torch for anything else
(dilation, groups other than 1 or depthwise, string padding, float64, inference without gradients).
`unpatch(model)` restores the original modules exactly.

## 19 more ops: `h618_torch.elem`

A roofline survey (`bench/op_roofline.py`) showed many everyday ops running at a small fraction of this board's copy bandwidth. `csrc/h618_elem.c` / `h618_torch/elem.py` adds NEON versions, each with autograd and a torch fallback. Measured against torch on the board (4 threads, `results/kernels-elem.txt`):

| op | speedup | | op | speedup |
|---|---|---|---|---|
| dropout (fwd+bwd) | 2.5-6.4x | | uint8 normalize (NCHW / NHWC->NCHW) | 6.2 / 6.5x |
| BatchNorm1d training | 5.2x | | ConvTranspose2d 2x2 s2 | 3.7x |
| bilinear / nearest upsample x2 | 5.0x / 5.0x | | clip_grad_norm_ | 4.9x |
| mish | 2.6x | | BCE-with-logits | 2.5x |
| AdamW step | 2.3x | | avg_pool2d 2x2 | 2.0x |
| L1 loss | 1.9x | | var(-1) | 1.9x |
| SGD momentum step | 1.6x | | smooth-L1 | 1.3x |
| max_pool2d (k3 s2) | 1.3x | | MSE loss | 1.2x |
| ELU | 1.2x | | log_softmax | 1.07x |

Measured and **left to torch** (no gain, so `elem.patch` skips them): sigmoid 0.66x, tanh 0.89x, leaky_relu 0.70x, hardswish 0.75x, softplus 1.0x, softmax 1.0x, embedding 1.0x. The functions still exist in `elem`; only `patch` leaves them out (`elem.USE`).

    from h618_torch import elem
    elem.patch(model)                                   # Mish / ELU / Dropout / BatchNorm1d / pooling / upsample / ConvTranspose2d / losses
    opt = elem.AdamW(model.parameters(), lr=1e-3)       # same numbers as torch.optim.AdamW (also elem.SGD)
    elem.clip_grad_norm_(model.parameters(), 1.0)
    x = elem.normalize_u8(images_uint8, mean, std, nhwc=True)

Dropout draws its mask from its own generator seeded from torch's, so `torch.manual_seed` still reproduces runs, but the values differ from torch's dropout. `tests/test_elem.py` checks 229 forward/gradient comparisons.

## 13 more ops: `h618_torch.elem2`

A second roofline survey (`bench/op_roofline2.py`, `results/roofline2.txt`) found more ops far below copy bandwidth. `csrc/h618_elem2.c` / `h618_torch/elem2.py` (autograd and torch fallback included; `results/kernels-elem2.txt`):

| op | speedup | | op | speedup |
|---|---|---|---|---|
| bernoulli mask, 1M | 44x | | cosine_similarity | 5.1x |
| rand, 1M | 26x | | avg_pool2d 3x3 s1 p1 | 5.0x |
| randn, 1M | 19x | | transpose(-1,-2).contiguous() | 2.4-3.3x |
| bilinear resize to any size | 1.3-6.2x | | rms_norm | 2.9x |
| pixel_unshuffle / pixel_shuffle | 2.3x / 1.3x | | masked_fill (same-shape mask) | 1.7x |
| sort along last dim | 1.2-1.3x | | swiglu (silu(a)*b) | 1.2x |

The random generators use their own generator seeded from torch's, so `torch.manual_seed` reproduces runs but the numbers are not torch's. Measured and **not faster than torch**: exp 0.82x, log 0.79x, sqrt 1.03x, gather 0.67-0.79x, masked_fill with a broadcast mask 0.94x. Those are in `elem2` and tested but you should leave them to torch. `tests/test_elem2.py` runs 139 checks.

## Conv1d: `h618_torch.seq`

oneDNN's 1-D convolution is slow on this chip for sequences up to 2048 long. `seq.conv1d(...)` / `seq.patch(model)` run those on PyTorch's native path: 1.1-2.6x forward and 1.0-1.3x forward+backward (`results/kernels-seq.txt`). Depthwise (grouped) and longer sequences stay on torch's default, where it was equal or faster. An unfold + matmul version lost for K>=5 and was dropped. The same survey found nothing to gain in scaled_dot_product_attention (torch's fused version is 1.5-7x faster than a hand-written matmul/softmax/matmul), `group_norm`, `layer_norm` or linear layers (`results/probe-conv1d-attention.txt`).

## `everything.patch(model)`: autotuned layers and the third batch of ops

    h618_torch.everything.patch(model)       # all module-level kernels + autotuned Conv/ConvTranspose/Linear
    opt = h618_torch.elem.AdamW(model.parameters(), lr=1e-3)

**Autotuned layers (`h618_torch.autolayer`).** Neither oneDNN nor torch's native kernels win everywhere on this chip. With oneDNN off, probe 3 (`results/probe3.txt`, fwd+bwd) measured: grouped 3x3 3.4x faster, 1x1 conv 2.5x, K>1152 conv 2.1x, 5x5 1.6x, strided 3x3 1.4x, ConvTranspose2d 2x2 4.5x, Linear 1.2-1.5x. Depthwise convs and small-channel 7x7 are faster with oneDNN. `autolayer` times each layer's real shape once (oneDNN, native, and our NEON conv kernels where eligible), then uses the winner for forward and backward. The first step is slower by 0.5-7 s; `autolayer.save()/load()` keeps the choices.

**Whole training steps** (AdamW, 4 threads, `bench/bench_everything.py`, `results/kernels-elem3-autolayer-everything.txt`):

| model | torch | torch, oneDNN off | `everything` | vs default / vs best torch setting |
|---|---|---|---|---|
| CNN with 5x5 and grouped convs | 752 ms | 547 | 410 | 1.84x / 1.34x |
| MobileNet-ish | 319 | 214 | 124 | 2.57x / 1.72x |
| U-Net-ish (ConvTranspose) | 179 | 107 | 76 | 2.36x / 1.42x |
| tiny transformer | 129 | 112 | 100 | 1.30x / 1.12x |
| MLP (BatchNorm1d, dropout) | 89 | 78 | 65 | 1.38x / 1.21x |

**`h618_torch.elem3`** (`csrc/h618_elem3.c`): bicubic resize 2.0-4.8x, instance_norm 1.3-2.3x (via group_norm), adaptive_avg_pool2d 1.1-1.5x, tanh 1.2x. Sigmoid (0.97x) and constant padding (0.92x) were not faster and are left to torch. `elem2.patch` now also covers PixelShuffle/Unshuffle, AvgPool2d(3,1,1), CosineSimilarity and RMSNorm. `tests/test_everything.py` checks whole models (outputs, gradients, deepcopy, unpatch, and that training reduces the loss).

## Data loading: `augment_u8` and `U8Loader`

A normal `DataLoader` with per-sample transforms (pad, random crop, flip, `ToTensor`, `Normalize`) spends nearly all its time in Python and in several passes over float32 copies. `h618_torch.elem3.U8Loader` keeps the dataset as one uint8 array and, for each batch, does shuffle-gather + random crop + flip + scale/normalize in **one NEON pass** straight to float32 (NCHW or NHWC), with counter-based random offsets so results are reproducible with a seed.

    from h618_torch.elem3 import U8Loader
    loader = U8Loader(images_u8, labels, batch_size=128, crop=32, pad=4, flip_p=0.5,
                      mean=(0.49, 0.48, 0.45), std=(0.25, 0.24, 0.26))
    for x, y in loader: ...

Measured on the Orange Pi Zero3 (`results/dataload.txt`, `bench/bench_dataload.py`):

| 10,000 images 32x32, crop 32, pad 4, batch 128 | images/s | speedup |
|---|---|---|
| DataLoader per-sample, 0 workers | 2,246 | 1.0x |
| DataLoader per-sample, 2 workers | 3,417 | 1.5x |
| batched torch ops | 3,722 | 1.7x |
| **U8Loader** | **58,084** | **25.9x** |
| U8Loader + prefetch thread | 40,364 | 18.0x |

64x64 images cropped to 56: 1,843 -> 24,952 images/s (13.5x). Honest caveats: inside a real training loop the model dominates, so a small-CNN epoch went from 23.9 s to 21.1 s (1.13x), and the prefetch thread is *slower* than plain `U8Loader` here because all four cores are already busy with the model. The win is largest for light models, evaluation and preprocessing. `tests/test_elem3.py` checks the output against a pure-PyTorch reference (75 checks).

## 115-architecture suite and the guard

`bench/arch_suite.py` builds 115 small architectures (VGG/ResNet/bottleneck/MobileNetV2/ConvNeXt/SqueezeNet blocks, autoencoders, VAEs, DCGAN generators and discriminators, MLPs with BatchNorm/LayerNorm/dropout, 1-D CNNs and TCNs, LSTM/GRU/RNN, GPT-style decoders with RMSNorm and SwiGLU, `nn.TransformerEncoder`, ViTs, recommenders, siamese nets, DeepLab-style dilated convs, pooling variants) and for each one checks that outputs and gradients match PyTorch, then times default PyTorch, PyTorch with its best oneDNN setting, and `everything.patch`. Full table: `results/arch-suite.txt`.

What the first run taught us, and what changed: patching was frequently *slower* for inference than PyTorch with oneDNN off (LSTM/GRU/RNN, the fused `nn.TransformerEncoder` path, tiny MLPs and recommenders) because no module patch can reach those and per-layer wrapper overhead outweighs the saved time on 1 ms models. `everything.patch` now has a whole-model guard: on the first call it times the patched model and the plain model, each with its better global oneDNN setting, and keeps the winner (buffers, gradients and RNG state are restored, so the tuning pass leaves no trace; the first call is slower by 0.1-3 s). Result on the board, all 115 cases, 0 mismatches:

| | vs default PyTorch (geomean / max) | vs PyTorch's best setting |
|---|---|---|
| training step | 1.8x / 4.7x | 1.3x, slowest case 1.03x (never slower) |
| inference | 1.6x / 5.0x | about 1.0-1.1x; a few small models still 0.8-0.85x (timing noise at 1-10 ms or guard error) |

So for inference the honest summary is: most of the gain over default PyTorch comes from picking the right oneDNN setting per model, and the NEON kernels add a margin mainly on convolution-heavy and elementwise-heavy nets (MobileNet-style 1.5-1.9x, activation-heavy VGG 1.7-2x, DCGAN generators up to 3x). Training is where the library helps most.

## Loading models: `load_model()`

```python
from h618_torch import load_model, save_checkpoint

model = load_model(lambda: MyModel(cfg), "model.pt")              # safe default
model = load_model(lambda: MyModel(cfg), "model.pt", mmap=True)   # fastest, read the note
save_checkpoint(model.state_dict(), "model.pt")                   # writes a new file, renames it
```

A 134 MB float32 checkpoint, three runs each, with the file already in the page cache
(`results/more-load.txt`). The first load from a cold SD card was not measured.

| Method | Ready to run | Peak process memory |
|---|---:|---:|
| `Model()` then `load_state_dict(torch.load(path))` | 1.96 to 1.99 s | 509 MB |
| `load_model(...)` | 0.22 to 0.24 s (one run: 2.6 s) | 398 MB |
| `load_model(..., mmap=True)` | **0.04 to 0.05 s** | **384 MB** |

With `mmap=True` the process also ended with 169 MB of private memory instead of 311 MB,
because the weights stay backed by the file. **The catch:** a plain `torch.save()` over that
same file killed the process with SIGBUS, and saving truncates the file first, so the
checkpoint is at risk. That is why mapping is opt-in. Use `save_checkpoint()`.

The usual PyTorch recipe (meta device plus `assign=True`) has traps that `load_model()`
handles (`results/load-traps.txt`):

- tied weights came apart: they are tied again;
- non-persistent buffers and tensors stored as plain attributes stayed empty: the model is
  loaded the ordinary way instead;
- an fp16 checkpoint made an fp16 model: weights are converted to the model's dtypes;
- `assign=True` is remembered in the state dict's hidden metadata, so reusing that dict makes
  a later "ordinary" load assign too. Our own first fallback had this bug, and a test caught it.

`model.h618_load` says whether the weights were assigned or mapped, and if not, why. `build`
may be called twice, so it should have no side effects.

## Common workflows

Each of these was measured first (`results/workflows.txt`), then built or written up.

| If you... | Do this | Measured on the board |
|---|---|---|
| train from tensors in memory | `fast_loader(loader)` | epochs 1.1x to 2.6x faster, same weights |
| have many separate inputs to run | batch them, else `ParallelModel` | worker threads add 1.5x to 2.2x on 6 of 9 models |
| use `torch.autocast("cpu", ...)` | **remove it** | bf16 about 70x slower |
| keep an EMA copy of the weights | `ema.lerp_(p, 1 - decay)` | 1.7x to 1.9x faster than `mul_().add_()` |
| set `num_workers` for speed | try `0` | did not help our training loops |
| transform images one at a time in `__getitem__` | transform the whole batch | about 5x faster |
| feed ever-changing input shapes | oneDNN off (see its caveats above) | removes a slower first pass |

### `fast_loader()`: the same batches, fetched at once

```python
from h618_torch import fast_loader

loader = fast_loader(DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True))
for xb, yb in loader:
    ...
```

`DataLoader` fetches a `TensorDataset` one sample at a time in Python and stacks the samples.
`fast_loader()` takes each batch out of the tensors in one operation. It is meant to be
indistinguishable: the same batches in the same order, new contiguous tensors, and the same use
of PyTorch's random numbers, so dropout in your loop draws the same values. In all ten training
comparisons below, the final weights were **bit-identical**.

| Data | Batch | Fetching one epoch | Training epoch, oneDNN on | Training epoch, oneDNN off |
|---|---:|---:|---:|---:|
| 100k x 16 features | 32 | 3.71 to 0.56 s (6.7x) | 1.3x | 1.4x |
| 100k x 16 features | 256 | 3.40 to 0.22 s (15.3x) | **2.3x** | **2.6x** |
| 20k x 784 features | 32 | 0.84 to 0.16 s (5.1x) | 1.2x | 1.3x |
| 20k x 784 features | 128 | 0.87 to 0.08 s (10.6x) | 1.3x | 1.3x |
| 4k x 3072 features | 64 | 0.25 to 0.04 s (5.9x) | 1.1x | 1.1x |

The smaller the model, the more of an epoch is data loading, so the more you gain. It works for
a `TensorDataset` or a `random_split()` / `Subset` of one, with the default collate function.
With `num_workers=0` any sampler works. With workers, only PyTorch's own samplers without your
own `generator=` qualify. In every other case you get **your own loader back**, unchanged, and
`fast_loader_reason(loader)` tells you why. The tests compare batches, memory layouts and the
random numbers drawn afterwards with the real `DataLoader`, including after an early `break`.

### Many separate inputs: batch first, then `ParallelModel`

If your inputs can be stacked, **batching is the first thing to try**. In an earlier run, batches
of 16 matched or beat running four inputs side by side on 8 of 9 models (MobileNet-like was the
exception). Check your model: with oneDNN off, batches of 16 made a small 1D convolution model
and MobileNet-like much slower.

When inputs arrive one at a time or differ in shape, give each core its own input:

```python
from h618_torch import ParallelModel

with ParallelModel(model.eval(), [x1, x2]) as pm:   # a few real inputs
    print(pm.report())
    outputs = pm.map(inputs)                         # same order; or pm.imap(stream)
```

It times one-at-a-time against four single-thread workers, each with oneDNN on and off, and
keeps the winner. Workers must be at least 1.1x faster. The threads share one copy of the
weights. Inputs per second:

| Model (one item per input) | Ordinary PyTorch | `map()` | Total gain | What the workers add* | Chosen |
|---|---:|---:|---:|---:|---|
| MLP 784-2048-2048-1024-10 | 22.6 | 212 | **9.4x** | 1.84x | workers, oneDNN off |
| LSTM 2 x 512, seq 64 | 1.19 | 10.3 | **8.7x** | 2.16x | workers, oneDNN off |
| small control policy | 540 | 2207 | **4.1x** | - | one at a time, oneDNN off |
| CNN 2 conv + 2 fc | 153 | 506 | **3.3x** | 1.84x | workers, oneDNN off |
| small 1D convolution net | 416 | 1211 | **2.9x** | 1.53x | workers, oneDNN off |
| DLRM-like | 143 | 310 | **2.2x** | - | one at a time, oneDNN off |
| MobileNet-like | 2.65 | 4.95 | **1.9x** | 1.79x | workers, oneDNN off |
| ResNet-10 | 34.7 | 62.3 | **1.8x** | 1.49x | workers, oneDNN off |
| Encoder 6L d384 | 3.08 | 5.13 | **1.7x** | - | one at a time, oneDNN off |

\*Against the best one-at-a-time setting in the same search. **Much of the total gain is just
oneDNN off**, which you can have without this class. For MobileNet-like, the best one-at-a-time
setting had oneDNN on. For the encoder, workers reached only 1.09x, under the bar.

Read before using it:

- Throughput goes up, but **each input takes longer**, because it runs on one core. For the
  lowest latency of a single input, use `optimize()`.
- It is for inference, in eval mode. Outputs are compared with default PyTorch.
- A model whose `forward` changes its buffers or module attributes, or one using this library's
  kernels, runs one at a time. The check cannot see everything, such as a global variable.
- While `map()` runs, the oneDNN switch is set for the whole process.
- Do not pass it an `optimize()` result: that is not meant to be called from several threads.

### `torch.autocast` on this CPU: don't

The Cortex-A53 has no fp16 or bf16 arithmetic. PyTorch still accepts `autocast`:

| Model, batch (forward only) | float32 | autocast bf16 | autocast fp16 |
|---|---:|---:|---:|
| MLP, 64 | 100 ms | 7113 ms | 213 ms |
| CNN, 16 | 35.5 ms | 2464 ms | `RuntimeError` |

These are with oneDNN on. With it off, float32 took 50 and 49 ms, bf16 was just as slow, and
fp16 ran the CNN in 531 ms. Code copied from a GPU or newer-CPU recipe often has this line.

### By model type

More patterns, measured in `results/patterns.txt`. None of these needs this library, except
where named.

**Language models**

- **Generating text: score only the last position.** `lm_head(h[:, -1:])` instead of
  `lm_head(h)[:, -1]` gave identical output. With 576 width, a 32,000-word vocabulary and
  oneDNN off, the head alone went from 242 to 14.7 ms for 128 positions (**16x**) and from 862
  to 14.7 ms for 512 (**59x**). With oneDNN on the gains were 5x and 29x. Many generation
  loops already do this, so check yours.
- **Training with many `-100` labels:** `labelled_cross_entropy(head, hidden, labels)` scores
  only labelled positions. Loss plus backward was **2.8x** faster with 25% labelled, 1.3x with
  75%, and unchanged at 100%. Loss and gradients matched.
- **`nn.MultiheadAttention`:** pass `need_weights=False` if you don't use the weights.
  Attention-only backward was up to 2.5x faster (small inputs, batch 32, oneDNN on), but often
  1.0x to 1.4x. Inference gained at most 1.1x. Outputs were identical; we did not compare
  the gradients.
- **`gelu(approximate="tanh")` is slower here** than exact GELU, by 1.4x to 1.8x.

**Recommendation models and large embedding tables**

`nn.Embedding(..., sparse=True)` updates only the rows a batch used. Whole training step,
256 x 8 lookups, oneDNN off:

| Table | SGD dense | SGD sparse | Adam dense | `SparseAdam` |
|---|---:|---:|---:|---:|
| 100,000 x 32 | 26.7 ms | 6.4 ms (**4.2x**) | 105 ms | 15.1 ms (**7.0x**) |
| 200,000 x 16 | 26.5 ms | 5.6 ms (**4.7x**) | 100 ms | 12.0 ms (**8.3x**) |

With plain SGD (no momentum or weight decay) the weights after 16 steps differed by at most
5e-7. **`SparseAdam` is not the same algorithm as Adam:** it updates statistics only for the
rows used, so check your model's quality. It only takes the sparse parameters; give the dense
ones to a normal optimizer.

**Recurrent networks:** for inference, use `optimize()`, which tries oneDNN off. That was 3.9x
faster for a GRU 2 x 512, 3.0x for a small GRU and 2.0x for a tanh RNN, but **1.8x slower** for
a small LSTM (1 x 64).

**U-Nets** (segmentation, diffusion): for training see `tune_training()` above. For inference,
channels_last with oneDNN on was best, about 1.2x.

**MobileNet-like networks:** do **not** turn oneDNN off for inference. It was 3.2x to 5.8x
slower.

**LoRA inference:** merge the adapters into the base weights. With oneDNN off that was 1.2x to
1.4x faster on stacks of 8 layers (output difference up to 7e-7).

**Ensembles of small MLPs** (uncertainty, RL critics): stack the weights and run one
`baddbmm` per layer. For 32 networks of width 64 at batch 1 this took 1.1 ms, against 9.6 ms
for a loop with oneDNN off (8.7x), 2.8 ms for `torch.vmap`, and 41 ms for a loop with default
settings. At batch 64 the gain over the loop was 1.9x. Turn oneDNN off for this.

```python
h = x.expand(n_models, -1, -1)                       # x: (batch, features)
for i, (weight, bias) in enumerate(stacked_layers):  # (n, out, in), (n, out)
    h = torch.baddbmm(bias[:, None], h, weight.transpose(1, 2))
    if i < len(stacked_layers) - 1:
        h = torch.relu(h)
```

**Graph networks:** no clear winner between `index_add` message passing and sparse COO or CSR
matrix products. CSR was the slowest in the backward pass.

### Smaller findings

- **EMA of weights:** `ema.lerp_(p, 1 - decay)` took 55 ms against 91 ms for
  `ema.mul_(decay).add_(p, alpha=1 - decay)` on 12.6M parameters in 3 tensors, and 14 against
  27 ms on 200 small tensors. The two formulas round slightly differently.
- **`DataLoader` workers:** in training epochs, `num_workers=2` did not speed up a small CNN
  and made a tiny MLP 8% to 21% slower. With a per-image Python transform and nothing else to
  compute, 4 workers gave only 1.27x. Doing the transform on the whole batch gave 5.3x.
- **Changing shapes:** with oneDNN on, the first pass over many new lengths or image sizes
  averaged 1.3x to 1.7x the time of later passes. With it off, there was no difference.
  For the convolution test, off was still slightly slower than a warmed-up oneDNN.
- **Preprocessing:** a single in-place scale and shift cut normalising one image from 0.86 to
  0.22 ms, but a batch of 16 gained only 1.1x. Resizing as uint8 first gained 1.1x to 1.3x and
  changes pixel values by up to about 0.017 (normalised units).
- **No gain:** `clip_grad_norm_(foreach=True)`.

## If you used an earlier version: three bugs are fixed

Please update. The first two raised no error, so rerun anything that depended on them.

1. **Training lost gradients.** Under `fast_mode()`, a matmul that needed gradients (`a @ b`,
   `mm`, `matmul`, `bmm`, `addmm`, `baddbmm`) returned the right output but passed **no
   gradient** through that matmul. `nn.Linear` and `F.linear` were not affected, so the
   training timings published here, which use them, still computed correct gradients.
2. **Inference used old weights.** After a weight changed (a training step, an in-place
   update), cached inference through `fast_mode()` or `FastLinear` kept multiplying by the
   **old** values if the shape was the same. Python noticed the change, but the C repack call
   did nothing for a key it already held.

3. **`torch.inference_mode()` crashed** with `Inference tensors do not track version counter` if
   it surrounded the first call of a process (when the library calibrates), or if a model's
   weights were created inside it. Weights like that are now simply not cached.

All three now have tests that compare against stock torch (`tests/test_grad.py`,
`tests/test_fastpath.py`). The failing runs from before the fixes are in
`results/bug-gradients-before.txt`, `results/bug-stale-weights-before.txt` and
`results/bug-inference-mode.txt`.

One limit remains: a weight changed through `.data` (as some EMA code does) leaves no trace the
cache can see. Call `h618_torch.release()` after doing that. Optimizer steps are covered,
including `fused=True`, which does not move PyTorch's version counter.

## Kernels against PyTorch's INT8

An earlier comparison, made **against PyTorch's default float32** (see above for the fairer
baseline). `torch INT8` is dynamic INT8 on the `onednn` engine. `H618_OPTS=wf16=1`, set before
first use, turns on fp16 weights.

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
(the C library did not change since). Python tests: `tune_training()` and
`labelled_cross_entropy()` 49/49 (three runs), `fast_loader()` and `ParallelModel` 63/63,
`optimize()` 44/44, `fuse_optimizer()` 43/43, `load_model()` 45/45; and with `wf16` off
and on, `inference_mode` 15/15, gradients 26/26, cached inference 46/46, weight cache 32/32,
cross-process 7/7 (`results/final-tests-training-tuner.txt`). The model tables further down come from the build before `wf16`, the shorter
Python path and the fixes, and compare with PyTorch's default.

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

**Use [`tune_training()`](#training-any-model-tune_training) to choose settings.** oneDNN off
helped most models, but made a small LSTM slower. These earlier measurements are one SGD step,
default PyTorch against `torch.backends.mkldnn.enabled = False`:

| Model, batch | Default | oneDNN off | Speedup |
|---|---:|---:|---:|
| MLP, 64 | 291 ms | 232 ms | **1.26x** |
| LoRA r8 on frozen 4 x 2048, 16 | 254 ms | 207 ms | **1.23x** |
| CNN, 64 | 294 ms | 262 ms | **1.12x** |
| ResNet-10, 16 | 1081 ms | 1059 ms | 1.02x |

It was also **more accurate**. Against a float64 reference, MLP gradients were off by 3.9e-4
with oneDNN and 4.1e-7 without it. The other three models checked were all around 1e-6 or
better, and each was closer with oneDNN off (`results/grad-accuracy.txt`; the ResNet and LoRA
checks used batch 4, the CNN batch 16). Check depthwise convolution models before using it. In
this sweep, the best the kernels added on top was nothing: oneDNN off alone was as fast or faster
on all four (`results/sweep-combos.txt`). `optimize()` is for inference; `tune_training()` is its
counterpart for training.

The rest of this section is the earlier work on the kernels, compared with the default.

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

**The optimizer step** can gain more. See [`fuse_optimizer()`](#training-fuse_optimizer),
and read its warning before using `fused=True` directly.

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

Speedup over **default** PyTorch, with oneDNN on (above 1.00x is faster; see
[the fairer comparison](#the-one-line-fix-onednns-linear-is-slow-here)). torch 2.15.0 CPU, 4 threads, `auto` mode,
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
git clone https://github.com/Tensoritis/h618-pytorch && cd h618-pytorch
sh csrc/build.sh test        # build (incl. the NEON training kernels), then run the C tests
pip install -e .             # in a venv that has torch
python -m h618_torch doctor  # check the setup
```

On aarch64 the build targets `-mcpu=cortex-a53`. On a PC the library builds with a portable C
path, which is for development only.

## Use

Most people only need [`optimize()`](#start-here-optimize) for inference,
[`tune_training()`](#training-any-model-tune_training) with
[`fuse_optimizer()`](#training-fuse_optimizer) for training,
[`load_model()`](#loading-models-load_model) for loading, and
[`fast_loader()` and `ParallelModel`](#common-workflows) for data and many inputs.
To use the kernels directly:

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
| `h618_torch/` | the PyTorch package (`auto.py` is `optimize()`, `optim.py` is `fuse_optimizer()`, `loading.py` is `load_model()`, `data.py` is `fast_loader()`, `parallel.py` is `ParallelModel`, `training.py` is `tune_training()`, `losses.py` is `labelled_cross_entropy()`, `kernels.py` / `conv.py` / `nnops.py` / `trainops.py` are the NEON training kernels, `infer.py` is `fuse_inference()`, `memory.py` is the memory guard `tune_training()` uses) |
| `tools/` | C correctness tests and randomized stress test (`h618_conv_test.c`, `h618_ops_test.c`, `h618_train_test.c` for the training kernels) |
| `bench/`, `tests/` | benchmarks and Python tests |
| `probe/` | the chip microprobe, the feasibility probes, and the delay and training measurements |
| `results/` | raw output from the board (trimmed where noted) |
| `docs/HARDWARE.md` | hardware findings |

For testing the 12-row scheduling code under AddressSanitizer on a PC, build with
`-DH618_TEST_12X8`, which swaps the assembly for a plain C copy of the same contract.

## License

GPL-3.0, see [LICENSE](LICENSE).
