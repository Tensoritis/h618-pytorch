# H618 hardware notes

What we could find out about the chip from user space on an **Orange Pi Zero3** (1 GB), running
DietPi / Debian 12 with kernel 6.12.66-current-sunxi64. Everything below was read-only: no
root, no driver loading, no register (MMIO) pokes. Raw output is in `results/`, and the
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
| Mali-G31 GPU | `gpu@1800000` (`arm,mali-bifrost`) | `panfrost` (bound) | not today, see below |
| Video decoder | `video-codec@1c0e000` | `cedrus` | no: fixed-function video |
| Crypto engine | `crypto@1904000` | `sun8i-ce` | no: fixed-function crypto |
| Display engine | `display-engine` | `sun4i-drm` | no |

### The GPU

The kernel side works: `panfrost` is bound and creates `/dev/dri/renderD128`. This library does
**not** use the GPU, and we did not benchmark it:

- the test user is not in the `render` group, so it cannot open the render node;
- the image has no OpenCL or Vulkan userspace, only Mesa's EGL/GBM pieces.

Fixing either one changes the system, which was out of scope. Newer Mesa releases have been
improving OpenCL on Panfrost, but we have not verified any version on a G31, and the GPU shares
the same DRAM as the CPU, which is already the bottleneck for several workloads (below).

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

## Ideas not yet tried

- **fp16 weight panels, widened with `fcvtl`.** The A53 has no fp16 arithmetic but can convert
  cheaply. Half the bytes could help the DRAM-bound batch-of-1 `Linear`. This is untested.
- **The GPU**, after the two system changes above.
