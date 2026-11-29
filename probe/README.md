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

## Python delay and training measurements

| File | Question | Run from the repository root |
|---|---|---|
| `delay_c.c`, `delay_py.py`, `delay_run.sh` | Is one call slower from Python than from C? | `sh probe/delay_run.sh <delay_c binary> <python> probe/delay_py.py` |
| `isolate.py` | What slows the wrapped call? One thing added at a time | `PYTHONPATH=. python probe/isolate.py` |
| `profile_wrap.py` | The cost of each piece of the Python wrapper | `PYTHONPATH=. python probe/profile_wrap.py` |
| `train_probe.py` | Optimizers, step phases, and the training matmuls | `PYTHONPATH=. python probe/train_probe.py` |
| `ab_fast.py` | The short path for cached inference, off and on | `PYTHONPATH=. python probe/ab_fast.py .` |
| `ab_train.py` | Who should run the backward matmuls | `PYTHONPATH=. python probe/ab_train.py .` |

`ab_fast.py` and `ab_train.py` set `ops.FASTPATH` and `ops.BACKWARD` in one process. The other
scripts were run on the code as it was before the short path existed.

## Which PyTorch options help? (run from the repository root)

| File | Question | Run |
|---|---|---|
| `sweep.py` | Every option on every model, one process each | `python probe/sweep.py drive out.jsonl . infer mlp:1 resnet:16` |
| `opbench.py` | Single operations with oneDNN on and off | `python probe/opbench.py .` |
| `gradcheck.py` | Are training gradients right with oneDNN off? | `python probe/gradcheck.py .` |
| `optimize_models.py` | What `optimize()` picks on each model, re-timed | `python probe/optimize_models.py mlp:1 lstm:1` |

For `sweep.py`, set `SWEEP_OPTIONS=base,no-onednn,...` to choose the options; `a+b` combines two.
Use `train` in place of `infer` for training steps.

## Training and loading (run from the repository root)

| File | Question | Run |
|---|---|---|
| `more_probe.py` | Thread counts, optimizer implementations, denormals, checkpoint loading | `python probe/more_probe.py threads . mlp:1`, or `optim`, `denormal`, `load .` |
| `fused_layout.py` | When is `fused=True` wrong? Plain PyTorch, no library needed | `python probe/fused_layout.py` |
| `fused_probe.py` | Every optimizer option against a float64 reference, and the loading traps | `python probe/fused_probe.py` |
| `train_speed.py` | Whole training steps with oneDNN off and `fuse_optimizer()` | `PYTHONPATH=. python probe/train_speed.py . mlp:64 dlrm:256` |

## Common workflows (run from the repository root)

| File | Question | Run |
|---|---|---|
| `workflow_probe.py` | Where do data loading, many separate inputs, changing shapes, autocast, EMA and preprocessing lose time? | `python probe/workflow_probe.py loader .`, or `extras`, `shapes`, `preprocess`, or `stream . mlp cnn` |
| `workflow_speed.py` | `fast_loader()` in training loops, and `ParallelModel` | `python probe/workflow_speed.py loader .`, or `parallel . mlp cnn` |

## Model types and training (run from the repository root)

| File | Question | Run |
|---|---|---|
| `patterns_probe.py` | Where do U-Nets, recurrent and graph networks, large embeddings, language-model heads, attention flags, ensembles, LoRA and single operations lose time? Each part is stopped if the board gets short of memory | `python probe/patterns_probe.py . unet rnn lmhead` (parts are listed at the top of the file) |
| `training_tuner.py` | What `tune_training()` picks, with whole steps timed again; sparse embeddings | `python probe/training_tuner.py . unet:4 gru:32`, or `. embed` |

