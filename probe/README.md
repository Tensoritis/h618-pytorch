# Microprobe

The program behind the timing, cache, bandwidth and kernel-race numbers in
[`docs/HARDWARE.md`](../docs/HARDWARE.md). It runs in user space and touches only its own memory.
AArch64 only.

```bash
cd probe
gcc -O3 -march=armv8-a -pthread -o probe probe.c -lm
taskset -c 0 ./probe     # timings and kernel race on one core
./probe                  # run again unpinned for the multi-core bandwidth figures
```

`gen_probe.py` writes `probe_insn.h` and `gen_kernels.py` writes the candidate kernels in
`kernels_12x8.h` (run either one and redirect its output).

## Feasibility probes

Each was written to decide whether a feature was worth building. Results are in `results/`.

| File | Question | Run |
|---|---|---|
| `gpu_probe.c` | Can the Mali-G31 add speed? (GLES 3.1 compute; needs access to `/dev/dri/renderD128`) | see below |
| `f16_probe.c` | Do fp16 weights speed up a batch-of-1 `Linear`? | `gcc -O3 -mcpu=cortex-a53 -pthread -o f16_probe f16_probe.c -lm` |
| `int8_probe.c`, `int8_torch.py` | The same for INT8, and PyTorch's number to beat | `gcc -O3 -mcpu=cortex-a53 -pthread -o int8_probe int8_probe.c -lm` |
| `conv_attn_probe.py` | Do convolutions or attention gain from the kernels? | `PYTHONPATH=. python probe/conv_attn_probe.py` from the repository root |

For the GPU probe, build the library first, then in this directory:

```bash
gcc -O2 -pthread -I../csrc -o gpu_probe gpu_probe.c ../csrc/libh618_neon.so -ldl -lm
./gpu_probe --device /dev/dri/renderD128
```

Read `int8_probe` with care: its lead did not survive in the finished feature
([HARDWARE.md](../docs/HARDWARE.md#fp16-weights-and-int8)).
