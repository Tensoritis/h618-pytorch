"""Where do everyday PyTorch workflows lose time on this board?

    python workflow_probe.py loader <repo>
    python workflow_probe.py extras <repo>
    python workflow_probe.py shapes <repo>
    python workflow_probe.py preprocess <repo>
    python workflow_probe.py stream <repo> <model>...
"""
import os
import statistics
import subprocess
import sys
import threading
import time

from more_probe import cool, timed


def say(*parts):
    print(*parts, flush=True)


# -------------------------------------------------------------------------- data loading --
def _datasets():
    import torch
    from torch.utils.data import Dataset

    class Images(Dataset):
        """uint8 images in memory with the usual per-sample transform (scale, flip, normalise)."""
        def __init__(self, n=4096):
            g = torch.Generator().manual_seed(0)
            self.x = torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8, generator=g)
            self.y = torch.randint(0, 10, (n,), generator=g)
            self.mean = torch.tensor([0.49, 0.48, 0.45]).view(3, 1, 1)
            self.std = torch.tensor([0.25, 0.24, 0.26]).view(3, 1, 1)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            img = self.x[i].float() / 255.0
            if torch.rand(()) < 0.5:
                img = img.flip(-1)
            return (img - self.mean) / self.std, self.y[i]

    return Images


def loader():
    import torch
    from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset
    torch.set_num_threads(4)

    def epoch(make):
        best = []
        for _ in range(3):
            cool()
            t0 = time.perf_counter()
            n = sum(len(batch[1]) for batch in make())
            best.append(time.perf_counter() - t0)
        return statistics.median(best), n

    for label, shape, n in (("784 floats", (784,), 50000), ("32x32x3 floats", (3, 32, 32), 20000),
                            ("16 floats", (16,), 100000)):
        x, y = torch.randn(n, *shape), torch.randint(0, 10, (n,))
        ds = TensorDataset(x, y)
        for batch in (32, 256):
            default, _ = epoch(lambda: DataLoader(ds, batch_size=batch, shuffle=True))
            batched, _ = epoch(lambda: DataLoader(
                ds, sampler=BatchSampler(RandomSampler(ds), batch, False), batch_size=None))

            def manual():
                perm = torch.randperm(n)
                for i in range(0, n, batch):
                    idx = perm[i:i + batch]
                    yield x[idx], y[idx]
            hand, _ = epoch(manual)
            say(f"LOADER tensors {label:15s} b{batch:<4d} DataLoader {default:7.2f} s | batch sampler "
                f"{batched:6.3f} s | index_select {hand:6.3f} s | speedup {default / hand:.1f}x")

    Images = _datasets()
    ds = Images()
    mean, std = ds.mean.unsqueeze(0), ds.std.unsqueeze(0)

    def batched_transform():
        perm = torch.randperm(len(ds))
        for i in range(0, len(ds), 64):
            idx = perm[i:i + 64]
            img = ds.x[idx].float().div_(255.0)
            flip = torch.rand(len(idx)) < 0.5
            img[flip] = img[flip].flip(-1)
            yield img.sub_(mean).div_(std), ds.y[idx]

    for workers in (0, 2, 4):
        t, _ = epoch(lambda: DataLoader(ds, batch_size=64, shuffle=True, num_workers=workers))
        say(f"LOADER images per-sample transform, workers={workers}: {t:6.2f} s per 4096")
    t, _ = epoch(batched_transform)
    say(f"LOADER images batched transform on the whole batch:   {t:6.2f} s per 4096")

    # the same, with a model training on the batches: do workers help or compete for 4 cores?
    from torch import nn
    for name, build in (("small-cnn", lambda: nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 64, 10))), ("tiny-mlp", lambda: nn.Sequential(
                nn.Flatten(), nn.Linear(3072, 64), nn.ReLU(), nn.Linear(64, 10)))):
        for mkl in (True, False):
            torch.backends.mkldnn.enabled = mkl
            row = []
            for how in ("workers=0", "workers=2", "workers=2 persistent", "batched"):
                torch.manual_seed(0)
                model = build()
                opt = torch.optim.SGD(model.parameters(), lr=0.01)
                keep = None
                if how.startswith("workers"):
                    n_w = int(how.split("=")[1].split()[0])
                    keep = DataLoader(ds, batch_size=64, shuffle=True, num_workers=n_w,
                                      persistent_workers="persistent" in how)

                def run_epoch():
                    for xb, yb in (keep if keep is not None else batched_transform()):
                        opt.zero_grad(set_to_none=True)
                        nn.functional.cross_entropy(model(xb), yb).backward()
                        opt.step()
                run_epoch()
                cool()
                t0 = time.perf_counter()
                run_epoch()
                run_epoch()
                row.append(f"{how} {(time.perf_counter() - t0) / 2:6.2f} s")
                del keep
            say(f"LOADER training epoch {name:9s} onednn={int(mkl)}: " + " | ".join(row))
        torch.backends.mkldnn.enabled = True


# ------------------------------------------------------------------ training loop extras --
def extras():
    import copy

    import torch
    from torch import nn
    torch.set_num_threads(4)
    for label, shapes in (("3 large (12.6M)", [(2048, 2048), (2048,)] * 3),
                          ("200 small (0.8M)", [(64, 64), (64,)] * 200)):
        params = [torch.randn(s, requires_grad=True) for s in shapes]
        for p in params:
            p.grad = torch.randn_like(p) * 1e-3
        row = []
        for tag, kw in (("default", {}), ("foreach=True", dict(foreach=True))):
            row.append(f"{tag} {timed(lambda: torch.nn.utils.clip_grad_norm_(params, 1e9, **kw), 1.0):7.2f} ms")
        say(f"EXTRA clip_grad_norm_ {label:17s} " + " | ".join(row))

        ema = [p.detach().clone() for p in params]

        def ema_loop():
            with torch.no_grad():
                for e, p in zip(ema, params):
                    e.mul_(0.999).add_(p, alpha=0.001)

        def ema_lerp():
            with torch.no_grad():
                for e, p in zip(ema, params):
                    e.lerp_(p, 0.001)

        def ema_foreach():
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for p in params], 0.001)
        say(f"EXTRA EMA update       {label:17s} mul_/add_ loop {timed(ema_loop, 1.0):7.2f} ms | lerp_ loop "
            f"{timed(ema_lerp, 1.0):7.2f} ms | _foreach_lerp_ {timed(ema_foreach, 1.0):7.2f} ms")

    models = {
        "mlp b64": (nn.Sequential(nn.Linear(784, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(),
                                  nn.Linear(2048, 10)), torch.randn(64, 784)),
        "cnn b16": (nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(64, 64, 3, 2, 1)), torch.randn(16, 3, 32, 32)),
    }
    for name, (model, x) in models.items():
        for mkl in (True, False):
            torch.backends.mkldnn.enabled = mkl
            row = []

            def run(dtype):
                def fn():
                    with torch.no_grad():
                        if dtype is None:
                            model(x)
                        else:
                            with torch.autocast("cpu", dtype=dtype):
                                model(x)
                return fn
            for tag, dtype in (("float32", None), ("autocast bf16", torch.bfloat16),
                               ("autocast fp16", torch.float16)):
                cool()
                try:
                    row.append(f"{tag} {timed(run(dtype), 1.0, 3, 1):9.1f} ms")
                except Exception as e:  # noqa: BLE001
                    row.append(f"{tag} {type(e).__name__}")
            say(f"EXTRA autocast {name} onednn={int(mkl)} " + " | ".join(row))
    torch.backends.mkldnn.enabled = True


# ------------------------------------------------------------------- varying input sizes --
def shapes():
    import torch
    from torch import nn
    torch.set_num_threads(4)

    layer = nn.TransformerEncoderLayer(256, 4, 512, batch_first=True, dropout=0.0)
    cases = {
        "linear stack, lengths 8..135": (nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256)),
                                         [torch.randn(1, 8 + i, 256) for i in range(128)]),
        "transformer layer, lengths 8..71": (layer, [torch.randn(1, 8 + i, 256) for i in range(64)]),
        "conv net, 64 image sizes": (nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(),
                                                   nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                                   nn.Conv2d(32, 32, 3, 1, 1)),
                                     [torch.randn(1, 3, 96 + 2 * i, 128) for i in range(64)]),
    }
    for name, (model, inputs) in cases.items():
        model.eval()
        for mkl in (True, False):
            torch.backends.mkldnn.enabled = mkl
            passes = []
            for _ in range(4):
                cool()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    for x in inputs:
                        model(x)
                passes.append((time.perf_counter() - t0) / len(inputs) * 1e3)
            say(f"SHAPES {name:34s} onednn={int(mkl)} mean ms per call: first pass {passes[0]:8.2f} | "
                f"later passes {statistics.median(passes[1:]):8.2f}")
    torch.backends.mkldnn.enabled = True


# ---------------------------------------------------------------------- image preprocess --
def preprocess():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    for batch in (1, 16):
        raw = torch.randint(0, 256, (batch, 3, 480, 640), dtype=torch.uint8)
        small = F.interpolate(raw, (224, 224), mode="bilinear", antialias=True)
        scale, shift = (1.0 / (255.0 * std)), (-mean / std)

        def naive():
            return (small.float() / 255.0 - mean) / std

        def inplace():
            return small.float().mul_(scale).add_(shift)

        want, got = naive(), inplace()
        say(f"PRE normalise b{batch:<3d} naive {timed(naive, 0.7):7.2f} ms | one scale and shift, in place "
            f"{timed(inplace, 0.7):7.2f} ms | max diff {float((want - got).abs().max()):.1e}")
        hwc = raw.permute(0, 2, 3, 1).contiguous()                  # what a camera or PIL gives

        def float_first():
            return F.interpolate(hwc.permute(0, 3, 1, 2).float(), (224, 224), mode="bilinear",
                                 antialias=True).div_(255.0).sub_(mean).div_(std)

        def uint8_first():
            return F.interpolate(hwc.permute(0, 3, 1, 2), (224, 224), mode="bilinear",
                                 antialias=True).float().mul_(scale).add_(shift)

        def uint8_contig():
            return F.interpolate(hwc.permute(0, 3, 1, 2).contiguous(), (224, 224), mode="bilinear",
                                 antialias=True).float().mul_(scale).add_(shift)
        a, b = float_first(), uint8_first()
        say(f"PRE resize 480x640 HWC -> 224 b{batch:<3d} float then resize {timed(float_first, 0.7):7.2f} ms | "
            f"resize uint8 then float {timed(uint8_first, 0.7):7.2f} ms | contiguous first "
            f"{timed(uint8_contig, 0.7):7.2f} ms | max diff {float((a - b).abs().max()):.1e} (normalised units)")


# ------------------------------------------------------------- many inputs, one at a time --
def _stream_model(key):
    import torch
    from torch import nn

    import bench_models as bm
    from more_probe import tiny_models
    from sweep import extra_models
    torch.manual_seed(0)
    extra = dict(extra_models(torch, nn), **tiny_models(torch, nn))
    if key in extra:
        build, inputs = extra[key]
    else:
        build, inputs = bm.CASES[key][1], bm.CASES[key][2]
    model = build().eval()
    torch.manual_seed(1)
    return model, inputs


def stream_one(repo, key, how):
    """Items per second for `how` over about 6 seconds, after a warm-up."""
    sys.path[:0] = [repo, os.path.join(repo, "bench"), os.path.join(repo, "probe")]
    import resource

    import torch
    kind, mkl = how.rsplit("/", 1)
    torch.backends.mkldnn.enabled = mkl == "on"
    seconds = 6.0

    if kind in ("one-stream", "batch4", "batch16"):
        torch.set_num_threads(4)
        batch = {"one-stream": 1, "batch4": 4, "batch16": 16}[kind]
        model, inputs = _stream_model(key)
        args = inputs(batch)
        with torch.inference_mode():
            model(*args)
            model(*args)
            done, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < seconds:
                model(*args)
                done += batch
        rate = done / (time.perf_counter() - t0)
        mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    elif kind == "4-threads":
        torch.set_num_threads(1)
        model, inputs = _stream_model(key)
        args = inputs(1)
        counts, stop = [0] * 4, threading.Event()

        def work(i):
            torch.set_num_threads(1)
            with torch.inference_mode():
                while not stop.is_set():
                    model(*args)
                    counts[i] += 1
        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        time.sleep(2)
        base, t0 = sum(counts), time.perf_counter()
        time.sleep(seconds)
        rate = (sum(counts) - base) / (time.perf_counter() - t0)
        stop.set()
        for t in threads:
            t.join()
        mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    else:                                              # 4 forked processes, one thread each
        import multiprocessing as mp
        torch.set_num_threads(1)                       # no OpenMP pool exists before the fork
        model, inputs = _stream_model(key)
        args = inputs(1)
        ctx = mp.get_context("fork")
        counts, stop = ctx.Array("q", 4, lock=False), ctx.Event()
        pss = ctx.Array("q", 4, lock=False)

        def work(i):
            torch.set_num_threads(1)
            with torch.inference_mode():
                while not stop.is_set():
                    model(*args)
                    counts[i] += 1
            for line in open("/proc/self/smaps_rollup"):
                if line.startswith("Pss:"):
                    pss[i] = int(line.split()[1])
        procs = [ctx.Process(target=work, args=(i,)) for i in range(4)]
        for p in procs:
            p.start()
        time.sleep(4)
        base, t0 = sum(counts), time.perf_counter()
        time.sleep(seconds)
        rate = (sum(counts) - base) / (time.perf_counter() - t0)
        stop.set()
        for p in procs:
            p.join(60)
        mem = sum(pss) // 1024
    say(f"RATE {rate:.3f} {mem}")


def stream(repo, keys):
    for key in keys:
        row = {}
        for kind in ("one-stream", "4-threads", "4-processes", "batch4", "batch16"):
            for mkl in ("on", "off"):
                cool()
                how = f"{kind}/{mkl}"
                try:
                    p = subprocess.run([sys.executable, os.path.abspath(__file__), "stream-one", repo, key, how],
                                       capture_output=True, text=True, timeout=300)
                    line = [l for l in p.stdout.splitlines() if l.startswith("RATE ")]
                    if not line:
                        tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or [""]
                        say(f"STREAM {key:13s} {how:16s} failed exit {p.returncode}: {tail[0][:150]}")
                        continue
                    rate, mem = float(line[-1].split()[1]), int(line[-1].split()[2])
                except subprocess.TimeoutExpired:
                    say(f"STREAM {key:13s} {how:16s} hung (over 300 s)")
                    continue
                row[how] = rate
                say(f"STREAM {key:13s} {how:16s} {rate:10.2f} items/s  {mem} MB")
        one = max((v for k, v in row.items() if k.startswith("one-stream")), default=None)
        four = max((v for k, v in row.items() if k.startswith("4-")), default=None)
        if one and four:
            say(f"STREAM-BEST {key:13s} best 4-way / best one-stream = {four / one:.2f}x")


if __name__ == "__main__":
    cmd = sys.argv[1]
    repo = os.path.abspath(sys.argv[2])
    sys.path[:0] = [repo, os.path.join(repo, "bench"), os.path.join(repo, "probe")]
    if cmd == "stream":
        stream(repo, sys.argv[3:])
    elif cmd == "stream-one":
        stream_one(repo, sys.argv[3], sys.argv[4])
    else:
        {"loader": loader, "extras": extras, "shapes": shapes, "preprocess": preprocess}[cmd]()
