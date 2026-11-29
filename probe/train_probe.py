"""Where does a training step spend its time on this board, and what could be faster?

    PYTHONPATH=. python train_probe.py
"""
import os
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import ops  # noqa: E402


def timed(fn, seconds=0.6, min_reps=3):
    fn()
    n, t0 = 0, time.perf_counter()
    while n < min_reps or time.perf_counter() - t0 < seconds:
        fn()
        n += 1
    return (time.perf_counter() - t0) / n


def race(variants, rounds=3, pause=6):
    got = {k: [] for k in variants}
    err = {}
    for _ in range(rounds):
        for name, fn in variants.items():
            if name in err:
                continue
            time.sleep(pause)
            try:
                got[name].append(timed(fn))
            except Exception as e:  # noqa: BLE001
                err[name] = f"{type(e).__name__}: {str(e)[:160]}"
    return {k: statistics.median(v) * 1e3 for k, v in got.items() if v and k not in err}, err


def temp():
    out = []
    for i in range(8):
        try:
            with open(f"/sys/class/thermal/thermal_zone{i}/temp") as f:
                out.append(int(f.read()) / 1000)
        except (OSError, ValueError):
            pass
    return max(out) if out else 0


def gemm_shapes():
    print("== the three matmuls of a Linear layer in training (batch B, in I, out O)", flush=True)
    for B, I, O in [(64, 784, 2048), (64, 2048, 2048), (64, 2048, 1024), (16, 384, 1536), (64, 2048, 8)]:
        x, w, g = torch.randn(B, I), torch.randn(O, I), torch.randn(B, O)
        cases = {
            "forward  x @ W^T": (lambda: F.linear(x, w), lambda: ops.gemm(x, w, transpose_b=True, force=True)),
            "backward g @ W": (lambda: g @ w, lambda: ops.gemm(g, w, force=True)),
            "wgrad    g^T @ x": (lambda: g.t() @ x, lambda: ops.gemm(g.t().contiguous(), x, force=True)),
        }
        for name, (a, b) in cases.items():
            err = ((a() - b()).norm() / a().norm()).item()
            ms, bad = race({"torch": a, "kernels": b})
            print(f"B={B} I={I} O={O} {name:18s} torch {ms.get('torch', 0):8.2f} ms  kernels "
                  f"{ms.get('kernels', 0):8.2f} ms  speedup {ms['torch'] / ms['kernels']:.2f}x  "
                  f"diff {err:.1e}  {temp():.0f}C {bad or ''}", flush=True)


def mlp():
    return torch.nn.Sequential(torch.nn.Linear(784, 2048), torch.nn.ReLU(), torch.nn.Linear(2048, 2048),
                               torch.nn.ReLU(), torch.nn.Linear(2048, 1024), torch.nn.ReLU(),
                               torch.nn.Linear(1024, 10))


def phases():
    print("== phases of one MLP training step, batch 64 (SGD)", flush=True)
    for mode in ("torch", "kernels", "torch", "kernels"):
        time.sleep(25)
        torch.manual_seed(0)
        model = mlp()
        opt = torch.optim.SGD(model.parameters(), lr=1e-4)
        x, y = torch.randn(64, 784), torch.arange(64) % 10
        t = {"forward": [], "backward": [], "step": []}
        ctx = h618_torch.fast_mode(precision="f32") if mode == "kernels" else torch.enable_grad()
        ops.MIN_MACS = ops.LINEAR_MIN_MACS = 16384
        with ctx:
            for it in range(14):
                opt.zero_grad(set_to_none=True)
                t0 = time.perf_counter()
                loss = F.cross_entropy(model(x), y)
                t1 = time.perf_counter()
                loss.backward()
                t2 = time.perf_counter()
                opt.step()
                t3 = time.perf_counter()
                if it >= 2:
                    for k, v in zip(t, (t1 - t0, t2 - t1, t3 - t2)):
                        t[k].append(v)
        print(f"{mode:8s} " + "  ".join(f"{k} {statistics.median(v) * 1e3:7.1f} ms" for k, v in t.items())
              + f"  {temp():.0f}C", flush=True)


def optimizers():
    print("== optimizer step alone on the MLP's parameters", flush=True)
    torch.manual_seed(0)
    base = [p.detach().clone() for p in mlp().parameters()]
    grads = [torch.randn_like(p) * 1e-3 for p in base]
    count = sum(p.numel() for p in base)
    print(f"parameters: {count}", flush=True)
    groups = {
        "SGD": (torch.optim.SGD, {}),
        "SGD momentum": (torch.optim.SGD, {"momentum": 0.9}),
        "AdamW": (torch.optim.AdamW, {}),
    }
    for label, (cls, kw) in groups.items():
        variants = {}
        for vname, extra in (("default", {}), ("foreach=False", {"foreach": False}), ("fused=True", {"fused": True})):
            try:
                params = [torch.nn.Parameter(p.clone()) for p in base]
                for p, g in zip(params, grads):
                    p.grad = g.clone()
                o = cls(params, lr=1e-5, **kw, **extra)
                o.step()
                variants[vname] = o.step
            except Exception as e:  # noqa: BLE001
                print(f"{label} {vname}: unavailable: {type(e).__name__}: {str(e)[:160]}")
        ms, bad = race(variants, pause=4)
        print(f"{label:13s} " + "  ".join(f"{k} {v:7.1f} ms" for k, v in ms.items()) + f"  {temp():.0f}C {bad or ''}",
              flush=True)
        del variants
    dst = torch.empty(count)
    src = torch.randn(count)
    ms, _ = race({"copy": lambda: dst.copy_(src), "add_": lambda: dst.add_(src, alpha=1e-5)})
    print(f"reference, one pass over {count} floats: " + "  ".join(f"{k} {v:.1f} ms" for k, v in ms.items()))


if __name__ == "__main__":
    torch.set_num_threads(4)
    ops.set_threads(4)
    print(f"torch {torch.__version__}")
    which = sys.argv[1:] or ["opt", "phases", "gemm"]
    for w_ in which:
        {"opt": optimizers, "phases": phases, "gemm": gemm_shapes}[w_]()
