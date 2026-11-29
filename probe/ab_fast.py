"""A/B in one process: the short path for cached Linear on and off, interleaved.

    PYTHONPATH=<repo> python ab_fast.py <repo>      (H618_OPTS=wf16=1 for fp16 weights)
"""
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.abspath(sys.argv[1]))
sys.path.insert(0, os.path.join(os.path.abspath(sys.argv[1]), "bench"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import ops, wcache  # noqa: E402
import bench_models as bm  # noqa: E402


def temp():
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) // 1000
    except OSError:
        return -1


def timed(fn, seconds, min_reps=4):
    fn()
    out, spent = [], 0.0
    while len(out) < min_reps or spent < seconds:
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
        spent += out[-1]
    return statistics.median(out)


def race(variants, rounds=6, seconds=0.5, pause=4):
    """variants: name -> (setup, fn). The order rotates every round."""
    got = {k: [] for k in variants}
    names = list(variants)
    for r in range(rounds):
        for name in names[r % len(names):] + names[:r % len(names)]:
            time.sleep(pause)
            setup, fn = variants[name]
            with setup():
                got[name].append(timed(fn, seconds))
    return {k: statistics.median(v) * 1e3 for k, v in got.items()}


class Plain:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def ours(fast):
    class Ctx:
        def __enter__(self):
            ops.FASTPATH = fast
            self.m = h618_torch.fast_mode(precision="f32")
            self.m.__enter__()

        def __exit__(self, *exc):
            self.m.__exit__(None, None, None)
    return Ctx


torch.set_num_threads(4)
ops.set_threads(4)
h618_torch.calibrate()
auto = (ops.MIN_MACS, ops.LINEAR_MIN_MACS)
print(f"calibrated thresholds: matmul {auto[0]}, linear {auto[1]}")

ONLY = [k for k in os.environ.get("AB_ONLY", "").split(",") if k]
print("== one cached Linear call through FastLinear, ms")
with torch.no_grad():
    for n in (() if ONLY else (256, 576, 1024, 2048)):
        torch.manual_seed(0)
        lin = torch.nn.Linear(n, n).eval()
        mine = torch.nn.Linear(n, n).eval()
        mine.load_state_dict(lin.state_dict())
        mine = h618_torch.convert(torch.nn.Sequential(mine))
        x = torch.randn(1, n)
        ops.MIN_MACS = ops.LINEAR_MIN_MACS = 0

        def setting(flag):
            class Ctx(Plain):
                def __enter__(self):
                    ops.FASTPATH = flag
            return Ctx
        ms = race({"torch": (Plain, lambda: lin(x)), "general": (setting(False), lambda: mine(x)),
                   "short": (setting(True), lambda: mine(x))}, seconds=0.3, pause=2)
        print(f"N={n:5d}  torch {ms['torch']:7.3f}  general {ms['general']:7.3f}  short {ms['short']:7.3f}  "
              f"saved {ms['general'] - ms['short']:+.3f}  {temp()}C", flush=True)

print("== whole models under fast_mode (f32 / wf16 follows H618_OPTS), ms")
ops.MIN_MACS, ops.LINEAR_MIN_MACS = auto
for key, batch in [("llm-decode", 1), ("mlp", 1), ("mlp", 32), ("encoder", 1), ("encoder", 8), ("vit", 1), ("vae", 1), ("dlrm", 1)]:
    if ONLY and key not in ONLY:
        continue
    if key not in bm.CASES:
        print(f"{key}: not in bench_models")
        continue
    _t, build, inputs, *_ = bm.CASES[key]
    torch.manual_seed(0)
    model = build().eval()
    args = inputs(batch)
    wcache.clear()

    def step():
        with torch.no_grad():
            return model(*args)
    ref = step().clone()
    diffs = []
    for flag in (False, True):
        with ours(flag)():
            diffs.append(((step() - ref).norm() / ref.norm()).item())
    before = ops.stats()["linear_hits"]
    with ours(True)():
        step()
    per_step = ops.stats()["linear_hits"] - before
    ms = race({"torch": (Plain, step), "general": (ours(False), step), "short": (ours(True), step)})
    print(f"{key:8s} b{batch:<3d} torch {ms['torch']:8.2f}  general {ms['general']:8.2f} "
          f"({ms['torch'] / ms['general']:.2f}x)  short {ms['short']:8.2f} ({ms['torch'] / ms['short']:.2f}x)  "
          f"diff {diffs[0]:.1e}/{diffs[1]:.1e}  short-path calls/step {per_step}  {temp()}C", flush=True)
