# H618 hardware notes

What we could find out about the chip from user space on an **Orange Pi Zero3** (1 GB), running
DietPi / Debian 12 with kernel 6.12.66-current-sunxi64. None of it needed root, driver
loading or register (MMIO) pokes. The one system change was made by the board's owner for the
GPU test: adding the test user to the `render` group. Raw output is in `results/`, and the
measurement code is in `probe/`.

## Is there an NPU?

**We found no sign of one.**

| Where we looked | What we saw |
|---|---|
| Every device-tree node with a `compatible` string | no NPU, VIP, TPU, APU, DSP or AI node |
| Platform devices and bound drivers | nothing NPU-like |
| `/dev` | no `vipcore`, `vip*` or `galcore` node |
| [H616 datasheet](https://linux-sunxi.org/images/3/30/H616_Datasheet_V1.0.pdf) (CNX Software and Andre Przywara's kernel patch describe the H618 as basically an H616 with a larger, 1 MB L2) | no NPU mentioned in the part we read (about the first three quarters of the text) |

The kernel does ship `etnaviv` (a driver for Vivante GPUs and NPUs), but this is a generic
sunxi kernel build and no device-tree node asks for it.

Limits of this answer: a device tree lists what the kernel was told about. We did not probe
undocumented address ranges, so this is strong evidence, not proof.

## Compute blocks that do exist

| Block | Device-tree node | Driver | Usable for PyTorch? |
|---|---|---|---|
| 4 x Cortex-A53 | `/cpus/cpu@0..3` | - | yes: this library |
| Mali-G31 GPU | `gpu@1800000` (`arm,mali-bifrost`) | `panfrost` (bound) | measured: no worthwhile gain, see below |
| Video decoder | `video-codec@1c0e000` | `cedrus` | no: fixed-function video |
| Crypto engine | `crypto@1904000` | `sun8i-ce` | no: fixed-function crypto |
| Display engine | `display-engine` | `sun4i-drm` | no |

### The GPU

**Measured, and not worth a backend on this board.**

`panfrost` is bound and creates `/dev/dri/renderD128`. The test user first had to join the
`render` group (`sudo usermod -aG render <user>`, undone with `sudo gpasswd -d <user> render`).
The image has no OpenCL or Vulkan userspace, but Mesa 22.3.6 offers **OpenGL ES 3.1 compute
shaders** on it, so [`probe/gpu_probe.c`](../probe/gpu_probe.c) uses those. It needs no
development headers and installs nothing.

| Measurement | GPU | For comparison, CPU |
|---|---:|---:|
| Dispatch round trip, median | 228 us | - |
| Multiply-add chains, fp32 | 6.2 GFLOP/s | about 11 GFLOP/s per core at 1.416 GHz |
| Memory read | 1.25 GB/s | 4.5 GB/s on four cores |
| fp32 matmul, 4x4 tiles, with transfers | 1.6-1.7 GFLOP/s | 8.1-17.4 GFLOP/s |

Asking for `mediump` gave the same arithmetic rate as `highp`.

A GPU much slower than the CPU can still help if the two work at the same time, but they share
the same DRAM and one CPU thread has to feed the GPU. We set the bar before measuring: build a
backend only if CPU plus GPU together reach **1.15x** the CPU alone, transfers included.

| Shape (M, N, K) | CPU alone | Together, 4 CPU threads | Together, 3 CPU threads |
|---|---:|---:|---:|
| 8, 1024, 1024 | 8.09 | 1.04x | 0.99x |
| 32, 1024, 1024 | 15.08 | 1.02x | 0.91x |
| 128, 1024, 1024 | 16.74 | 1.02x | 0.85x |
| 512, 512, 512 | 17.39 | 0.99x | 0.83x |

The best case was 1.04x, so **the library does not use the GPU.**

The 8x8-tile shader variant was about ten or more times slower than 4x4, and it returned
**wrong results** for M=32 and M=128 (relative error 0.34 and 0.85) while passing for M=8 and
M=512. The same shader passed on Mesa's software renderer on a PC. We did not find the cause,
so treat compute results from this driver stack as something to verify.

Limits of this answer: one shader design family, one old Mesa version, fp32 only, and an
unknown GPU clock. A newer Mesa with OpenCL or Vulkan was not tried. The results do not say
what the silicon could do with a different software stack. Raw output:
[`results/gpu-probe.txt`](../results/gpu-probe.txt).

## CPU

Four Cortex-A53 cores, 480-1416 MHz, **plain Armv8.0**: `fp asimd aes pmull sha1 sha2 crc32`.
There is no `asimddp` (dot product) and no `asimdhp` (fp16 arithmetic). Do not build with
`-march=armv8.2-a`: such a binary can die with `SIGILL` here.

### Caches: the kernel reports the wrong L2 size

sysfs says the shared L2 is **256 KB**. A pointer chase says it is **1 MB**:

| Working set | Latency per load |
|---|---:|
| 16 KB | 2.1 ns |
| 64 KB | 9.5 ns |
| 128 - 768 KB | 11.2 - 11.5 ns |
| 1024 KB | 41.6 ns |
| 1536 KB | 132.8 ns |
| 4 MB and up | 186 - 194 ns |

Latency stays flat far beyond 256 KB and only climbs at the 1 MB edge, which agrees with the
published H618 figure. Software that sizes its blocks from sysfs will get this chip wrong.

L1 is 32 KB data + 32 KB instruction per core.

### Memory

Sequential reads, 32 MiB per thread:

| Threads | Pinned to one core | Free to use all cores |
|---:|---:|---:|
| 1 | 1.58 GB/s | 1.57 GB/s |
| 2 | 1.59 GB/s | 3.02 GB/s |
| 4 | 1.60 GB/s | 4.51 GB/s |

(The pinned column is a control: all threads share one core.)

This explains a ceiling in the benchmarks. A batch-of-1 `Linear(1024, 1024)` reads a 4 MB
weight to do about 2 million multiply-adds, so it waits on DRAM: the cached-weight kernel gives
the same 0.81 GFLOP/s (1 thread) with the old and new micro-kernels, and only more threads or
fewer weight bytes can raise it.

### Instruction timings

Measured with the clock at 1.413 GHz (checked with a chain of dependent adds):

| Sequence | Cycles |
|---|---:|
| 24 independent `fmla v.4s` (also by element) | 25 |
| 24 independent `fmla v.2s` | 13 |
| 24 `fmla v.4s` in one dependency chain | 96 (latency 4) |
| 24 FMLAs + 6 `ldr q` spread between them | 61 (about 6 per load) |
| 24 FMLAs + 12 `ldr d` | 43 (1.5 per load) |
| 24 FMLAs + 12 `ldr x` | 25 (the loads were free) |
| 24 FMLAs + 12 `ins v.d[1], x` | 43 (1.5 per insert) |

So the core sustains about one 4-lane FMA per cycle (about 11 GFLOP/s peak per core at
1.416 GHz), and vector loads placed between FMAs are expensive.

## Choosing the micro-kernel

Integer loads dual-issue with FMA, so a well-known A53 technique builds each vector from
`ldr d` + `ldr x` + `ins`. We wrote that and two other 12x8 kernels and raced them against the
previous 4x8 intrinsics kernel (one core, data in L1, every result checked):

| Kernel (kc = 256) | GFLOP/s |
|---|---:|
| 4x8, NEON intrinsics (before) | 4.71 |
| **12x8, `ldr q` grouped at the top of each step** | **7.00** |
| 12x8, `ldr d` + `ldr x` + `ins`, grouped | 5.24 |
| 12x8, same loads spread between the FMAs | 4.90 |

The plain version won: the free integer load is paid back by the `ins` that follows it. This is
why the kernel was picked by measurement and not by recipe. The winner is generated by
`csrc/gen_kernel_a53.py`. It uses 24 accumulator registers and reads the same packed layout as
before (three 4-row panels of A, one 8-column panel of B).

Speed inside the full library (packing, threading and all) is in `results/kernels-compare.txt`.

## Block sizes

`kc` and `nc` were swept on 4 threads (`results/kernels-blocksize-sweep.txt`). `kc=128` was
clearly worse for large batches. `kc` 256-384 and `nc` 256-512 were within several percent of
each other in single short runs, which is too close to justify changing the defaults
(`kc=256`, `nc=768`). You can try your own with `H618_OPTS="kc=384 nc=512"`.

## Thermal note

The CPU thermal zone has passive trip points at 60 and 70 °C (critical: 110 °C). A bare board
reaches 60 °C during multi-core benchmarks, so long runs can be slower than short ones. The
model benchmark rotates between modes in each round so that heat affects all of them.

## fp16 weights and INT8

The A53 has no fp16 arithmetic but converts cheaply with `FCVTL`. `probe/f16_probe.c` raced
batch-of-1 kernels: on shapes that do not fit in cache, fp16 weights with a software prefetch
ran at **1.8x to 2.6x** the speed of the best fp32 kernel on four threads (`results/f16-probe.txt`). That became the
`wf16` option; model results are in the README.

`probe/int8_probe.c` did the same for INT8 using `SMULL` and `SADALP` (no `SDOT` on this core).
As standalone kernels they were 1.8x to 2.3x faster than the fp16 kernels on the large shapes,
and 2.3x to 5.2x faster than PyTorch's best INT8 on the same shapes. The finished library feature
did not keep that lead: on whole models PyTorch's INT8 was faster on every row.

**Lesson:** a standalone kernel loop with long-lived threads was too optimistic. Threads that
stay busy on their own slice are not the same as one library call at a time from Python. In C,
four-thread INT8 through the library took 1.04 ms per 2048x2048 call back to back and 1.41 ms
with 2 ms gaps. From Python it took about 1.8 ms in the diagnostic and 2.5 ms in the model
benchmark (`results/thread-diag.txt`, `results/models-int8.txt`).

## Ideas not yet tried

- **Why the C kernel itself runs slower when Python code runs between calls** (up to about
  170 us per call on a 576-wide float32 layer). The rest of the Python delay is explained
  (README, "Python call overhead"). Measuring cache misses would test the cache explanation.
- **Training.** Faster backward kernels: they reached only 0.25x to 0.76x of PyTorch.
  Choosing the kernels for the forward pass automatically.
- **A newer Mesa** with OpenCL or Vulkan on the GPU.
