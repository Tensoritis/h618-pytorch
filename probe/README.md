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
