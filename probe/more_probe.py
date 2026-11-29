"""Speedups that optimize() does not cover: thread count, optimizer implementation,
denormals, and how a checkpoint is loaded.

    python more_probe.py threads <repo> <model:batch>...
    python more_probe.py optim
    python more_probe.py denormal
    python more_probe.py load <scratch-dir>
"""
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time


def temp():
    best = 0
    for i in range(8):
        try:
            best = max(best, int(open(f"/sys/class/thermal/thermal_zone{i}/temp").read()) // 1000)
        except (OSError, ValueError):
            pass
    return best


def cool(limit=55, wait=60):
    t0 = time.time()
    while temp() > limit and time.time() - t0 < wait:
        time.sleep(2)


def timed(fn, seconds=0.7, least=5, warm=2):
    for _ in range(warm):
        fn()
    times, spent = [], 0.0
    while len(times) < least or (spent < seconds and len(times) < 2000):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
        spent += times[-1]
    return statistics.median(times) * 1e3


# ------------------------------------------------------------------------------- threads --
def tiny_models(torch, nn):
    def policy():
        return nn.Sequential(nn.Linear(64, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 8))

    def tabular():
        return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def audio():
        return nn.Sequential(nn.Conv1d(40, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 64, 3, padding=1),
                             nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 12))

    return {
        "tiny-policy": (policy, lambda B: (torch.randn(B, 64),)),
        "tiny-tabular": (tabular, lambda B: (torch.randn(B, 32),)),
        "tiny-conv1d": (audio, lambda B: (torch.randn(B, 40, 101),)),
    }


def threads_one(repo, spec):
    import torch
    import torch.nn as nn
    sys.path[:0] = [repo, os.path.join(repo, "bench"), os.path.join(repo, "probe")]
    import bench_models as bm
    from sweep import extra_models
    key, batch = spec.split(":")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    extra = dict(extra_models(torch, nn), **tiny_models(torch, nn))
    if key in extra:
        build, inputs = extra[key]
    else:
        build, inputs = bm.CASES[key][1], bm.CASES[key][2]
    model = build().eval()
    torch.manual_seed(1)
    args = inputs(int(batch))

    def run():
        with torch.inference_mode():
            return model(*args)

    configs = [(o, n) for o in (True, False) for n in (1, 2, 3, 4)]
    got = {c: [] for c in configs}
    for round_ in range(3):
        order = list(configs)
        random.Random(round_).shuffle(order)
        for onednn, n in order:
            cool()
            torch.backends.mkldnn.enabled = onednn
            torch.set_num_threads(n)
            got[(onednn, n)].append(timed(run, 0.4, 3))
    med = {c: statistics.median(v) for c, v in got.items()}
    for onednn in (True, False):
        cells = "  ".join(f"t{n} {med[(onednn, n)]:9.3f}" for n in (1, 2, 3, 4))
        print(f"THREADS {key:15s} b{batch:<4s} onednn={int(onednn)}  {cells}  ms", flush=True)
    best = min(med, key=med.get)
    print(f"BEST    {key:15s} b{batch:<4s} onednn={int(best[0])} threads={best[1]}  "
          f"vs default {med[(True, 4)] / med[best]:.2f}x  vs best 4-thread "
          f"{min(med[(True, 4)], med[(False, 4)]) / med[best]:.2f}x", flush=True)


# ----------------------------------------------------------------------------- optimizer --
def optim():
    import torch
    torch.set_num_threads(4)
    sets = {
        "3-large (12.6M)": [(2048, 2048), (2048,)] * 3,
        "200-small (0.8M)": [(64, 64), (64,)] * 200,
        "conv-like (2.4M)": [(256, 256, 3, 3), (256,)] * 4,
    }
    kinds = {
        "SGD+momentum": (torch.optim.SGD, dict(lr=1e-3, momentum=0.9)),
        "SGD+momentum+wd": (torch.optim.SGD, dict(lr=1e-3, momentum=0.9, weight_decay=1e-4)),
        "Adam": (torch.optim.Adam, dict(lr=1e-3)),
        "AdamW": (torch.optim.AdamW, dict(lr=1e-3)),
    }
    variants = {"default": {}, "foreach": dict(foreach=True), "fused": dict(fused=True)}
    for set_name, shapes in sets.items():
        for kind, (cls, kw) in kinds.items():
            reference = None
            row = []
            for variant, extra in variants.items():
                cool()
                try:
                    torch.manual_seed(0)
                    params = [torch.randn(s, requires_grad=True) for s in shapes]
                    for p in params:
                        p.grad = torch.randn_like(p) * 0.1
                    opt = cls(params, **kw, **extra)
                    for _ in range(10):
                        opt.step()
                    value = torch.cat([p.detach().flatten().double() for p in params])
                    if reference is None:
                        reference = value
                    # how far the update differs, relative to the size of the update itself
                    torch.manual_seed(0)
                    start = torch.cat([torch.randn(s).flatten().double() for s in shapes[:1]])
                    moved = (reference[:start.numel()] - start).norm().item()
                    diff = (value - reference).norm().item() / max(moved, 1e-30)
                    ms = timed(opt.step, 1.0, 5)
                    row.append(f"{variant} {ms:8.2f} ms (diff {diff:.0e})")
                    del params, opt, value
                except Exception as e:  # noqa: BLE001
                    row.append(f"{variant} {type(e).__name__}: {str(e).splitlines()[0][:80]}")
            print(f"OPTIM {set_name:17s} {kind:16s} " + " | ".join(row), flush=True)


# ------------------------------------------------------------------------------ denormals --
def denormal_one(when):
    import torch
    torch.set_num_threads(4)
    supported = None
    if when == "before":
        supported = torch.set_flush_denormal(True)
    a = torch.randn(2048, 2048)
    a @ a                                        # starts the thread pool
    if when == "after":
        supported = torch.set_flush_denormal(True)
    out = {"when": when, "supported": supported}
    for label, scale in (("normal", 1.0), ("denormal", 1e-40)):
        x = torch.full((4_000_000,), scale)
        w = torch.full((512, 512), scale)
        v = torch.randn(64, 512)
        out[f"mul_{label}"] = round(timed(lambda: x * 0.9, 0.5), 3)
        out[f"add_{label}"] = round(timed(lambda: x + x, 0.5), 3)
        out[f"matmul_{label}"] = round(timed(lambda: v @ w, 0.5), 3)
        out[f"sum_{label}"] = round(timed(lambda: x.sum(), 0.5), 3)
    # Adam whose moments have decayed into the denormal range, as happens to weights whose
    # gradient stays exactly zero (unused embedding rows, dead ReLU units)
    for label, level in (("normal", 1e-3), ("denormal", 1e-40)):
        p = torch.randn(2_000_000, requires_grad=True)
        p.grad = torch.zeros_like(p)
        opt = torch.optim.Adam([p], lr=1e-3)
        opt.step()
        state = opt.state[p]

        def step(state=state, level=level, opt=opt):
            state["exp_avg"].fill_(level)
            state["exp_avg_sq"].fill_(level)
            opt.step()
        out[f"adam_{label}"] = round(timed(step, 1.0), 2)
    print("DENORMAL " + json.dumps(out), flush=True)


# --------------------------------------------------------------------------------- loading --
def build_big():
    from torch import nn
    return nn.Sequential(*[nn.Sequential(nn.Linear(2048, 2048), nn.ReLU()) for _ in range(8)])   # 134 MB


def load_one(how, path):
    t_import = time.perf_counter()
    import torch
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    if how == "classic":
        model = build_big()
        model.load_state_dict(torch.load(path, weights_only=True))
    elif how == "mmap":
        model = build_big()
        model.load_state_dict(torch.load(path, weights_only=True, mmap=True))
    elif how == "meta+mmap+assign":
        with torch.device("meta"):
            model = build_big()
        model.load_state_dict(torch.load(path, weights_only=True, mmap=True), assign=True)
    elif how in ("load_model", "load_model-mmap"):
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import h618_torch
        t0 = time.perf_counter()
        model = h618_torch.load_model(build_big, path, mmap=how.endswith("mmap"))
        assert model.h618_load["assigned"], model.h618_load
    model.eval()
    ready = time.perf_counter() - t0
    x = torch.ones(1, 2048)
    t1 = time.perf_counter()
    with torch.inference_mode():
        y = model(x)
    first = time.perf_counter() - t1

    def run():
        with torch.inference_mode():
            model(x)
    later = timed(run, 0.7)
    status = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
    kb = lambda key: int(status.get(key, "0 kB").split()[0]) // 1024
    print("LOAD " + json.dumps({"how": how, "import_s": round(t0 - t_import, 2), "ready_s": round(ready, 3),
                                "first_s": round(first, 3), "later_ms": round(later, 2),
                                "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                                "private_mb": kb("RssAnon"), "file_backed_mb": kb("RssFile"),
                                "checksum": round(y.double().sum().item(), 4)}), flush=True)


def load(scratch):
    path = os.path.join(scratch, "load_probe.pt")
    subprocess.run([sys.executable, "-c",
                    "import sys,torch;sys.path.insert(0,sys.argv[1]);import more_probe as m;"
                    "torch.manual_seed(0);torch.save(m.build_big().state_dict(),sys.argv[2])",
                    os.path.dirname(os.path.abspath(__file__)), path], check=True)
    try:
        for round_ in range(3):
            for how in os.environ.get("LOAD_HOWS", "classic,mmap,meta+mmap+assign,load_model,load_model-mmap").split(","):
                cool()
                subprocess.run([sys.executable, os.path.abspath(__file__), "load-one", how, path], check=True)
    finally:
        os.remove(path)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "threads":
        for spec in sys.argv[3:]:
            subprocess.run([sys.executable, os.path.abspath(__file__), "threads-one",
                            os.path.abspath(sys.argv[2]), spec], timeout=900)
    elif cmd == "threads-one":
        threads_one(sys.argv[2], sys.argv[3])
    elif cmd == "optim":
        optim()
    elif cmd == "denormal":
        for when in ("never", "before", "after"):
            cool()
            subprocess.run([sys.executable, os.path.abspath(__file__), "denormal-one", when], timeout=600)
    elif cmd == "denormal-one":
        denormal_one(sys.argv[2])
    elif cmd == "load":
        load(sys.argv[2])
    elif cmd == "load-one":
        load_one(sys.argv[2], sys.argv[3])
