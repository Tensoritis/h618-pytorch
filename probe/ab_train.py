"""A/B in one process: who runs Linear's backward matmuls, torch or the kernels.

    PYTHONPATH=<repo> python ab_train.py <repo>
"""
import contextlib
import copy
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.abspath(sys.argv[1]))
sys.path.insert(0, os.path.join(os.path.abspath(sys.argv[1]), "bench"))

import torch  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import ops  # noqa: E402
import bench_models as bm  # noqa: E402


def temp():
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) // 1000
    except OSError:
        return -1


torch.set_num_threads(4)
ops.set_threads(4)
h618_torch.calibrate()
auto = (ops.MIN_MACS, ops.LINEAR_MIN_MACS)
print(f"calibrated thresholds: matmul {auto[0]}, linear {auto[1]}")
print("one SGD training step, ms (median of rotating rounds); grad = first-step gradient difference from torch")


@contextlib.contextmanager
def mode(backward, thresholds):
    if backward is None:
        yield
        return
    ops.BACKWARD = backward
    ops.MIN_MACS, ops.LINEAR_MIN_MACS = thresholds
    with h618_torch.fast_mode(precision="f32"):
        yield


VARIANTS = {"torch": (None, None), "all-kernels": ("kernels", (16384, 16384)),
            "fwd-kernels bwd-torch": ("torch", (16384, 16384)),
            "auto bwd-torch": ("torch", auto)}
ONLY = [k for k in os.environ.get("AB_ONLY", "").split(",") if k]
ROUNDS = int(os.environ.get("AB_ROUNDS", "5"))
for key in ONLY or ("mlp", "lora", "encoder", "vae", "dlrm"):
    if key not in bm.CASES or not bm.CASES[key][4]:
        continue
    _t, build, inputs, _ib, batch, loss_fn = bm.CASES[key]
    torch.manual_seed(0)
    base = build().train()
    args = inputs(batch)
    steps, grads, times = {}, {}, {}
    for name, (bw, th) in VARIANTS.items():
        model = copy.deepcopy(base)
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-4)

        def step(model=model, opt=opt):
            opt.zero_grad(set_to_none=True)
            loss_fn(model(*args), batch).backward()
            opt.step()
        torch.manual_seed(1)
        with mode(bw, th):
            loss_fn(model(*args), batch).backward()
        grads[name] = bm.flat_grads(model)
        steps[name], times[name] = step, []
    names = list(VARIANTS)
    for r in range(ROUNDS):
        for name in names[r % len(names):] + names[:r % len(names)]:
            time.sleep(5)
            with mode(*VARIANTS[name]):
                steps[name]()
                got, spent = [], 0.0
                while len(got) < 3 or spent < 1.0:
                    t0 = time.perf_counter()
                    steps[name]()
                    got.append(time.perf_counter() - t0)
                    spent += got[-1]
            times[name].append(statistics.median(got))
    base_ms = statistics.median(times["torch"]) * 1e3
    print(f"{key} b{batch}: " + " | ".join(
        f"{n} {statistics.median(times[n]) * 1e3:.1f} ({base_ms / (statistics.median(times[n]) * 1e3):.2f}x) "
        f"grad {bm.rel_diff(grads[n], grads['torch']):.1e}" for n in names) + f" | {temp()}C", flush=True)
