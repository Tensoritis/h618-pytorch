# v46 notes (Orange Pi Zero3, H618, 1 GB, torch 2.15.0+cpu, DietPi, kernel 6.12)

## Changed
- `h618_torch/memory.py` (new): `available()`, `release()` (gc + malloc_trim), `peak_reset()/peak_since()`, `tensors_bytes()`.
- `h618_torch/training.py`: `tune_training(..., reserve_mb=96)` checks free memory first (MemoryError if the default cannot fit),
  gives freed heap back between search copies, and skips options that would not fit, naming the reason in the report.
- `h618_torch/doctor.py`: reports free memory, swap, CPU governor (informational).
- `tests/test_training.py`: section 5, memory behaviour (57/57 pass on the board).
- `tests/test_xproc.py`: removes its temp dir; /tmp is tmpfs (RAM) here and each run left ~2 MB.

## Measured
- encoder:8 training search, previously stopped by the memory guard (exit -9), completed: default 6659 ms -> tuned+fused 4367 ms (1.53x). One run; not isolated from free-memory luck.
- zram (lz4, 700 MB) vs SD-card swap, 1100 MB working set on a ~770 MB-available board: fill 72.0 s vs 70.7 s, later passes timed out in both. No benefit. Not recommended.
- CPU governor schedutil vs performance, 3 rounds, cold start / steady training / inference: identical within ~1%. No change needed.
- torch.compile (inductor, g++ 12): encoder 105.4 ms eager vs 105.6 ms compiled (1.00x), 17.6 s compile, 432 MB peak. mlp and cnn failed with CppCompileError (cause not diagnosed). Not worth it.

## Why the bridge kept dropping (jobs 071-074)
- dmesg on the board: `oom-killer` killed a `python` with 644 MB anon RSS at 04:46:33. The ssh session runs inside tailscaled's cgroup, so the kill ended the session and the bridge reported "stopped". The board itself did not crash (it had been rebooted earlier, uptime 51 min).
- The job was a torch.profiler run of mobilenet:8 / unet:4 training steps. Do not profile with batches that big on 1 GB.
- Per-phase memory (job 073): mobilenet batch 1 peaks ~85-95 MB in the first iteration, ~7-19 MB after; batch 2 ~86-94 MB, then ~16 MB. oneDNN on/off differ little. So the 700 MB dip seen in job 072 was NOT the training step; it was most likely the profiler's own post-processing (not isolated).
- Profile (batch 2 / 1): MobileNet oneDNN-on: 54% convolution_backward, 13% mkldnn_convolution. U-Net oneDNN-off: 48% _slow_conv2d_backward, 24% _slow_conv2d_forward; oneDNN-on 66% convolution_backward. The optimizer is ~3%.
- Follow-up idea not done: have tune_training measure memory on a quarter-size batch first and extrapolate, so the default option cannot be OOM-killed at full batch.
