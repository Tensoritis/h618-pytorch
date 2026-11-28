"""What to expect for different model architectures: stock PyTorch vs the h618 kernels.

    python3 bench/bench_models.py                        # every model, inference and training
    python3 bench/bench_models.py --threads 8,2 --only mlp,vit,llm-decode
    python3 bench/bench_models.py --quick --json results.json
    python3 bench/bench_models.py --list

Modes
  torch   stock PyTorch CPU
  f32     fast_mode(precision="f32"), every matmul of at least --min-macs on the kernels
  f16     the same with fp16 operands and fp32 accumulation
  auto    fast_mode() with the calibrated threshold: what a user gets by default

Fairness: the modes take turns over several rounds (so thermal drift hits all of them), the
same thread count is given to torch and to the kernels, and with several --threads values the
summary compares the BEST torch time with the best time of each mode. "diff" is the relative
difference from torch's fp32 result: outputs for inference, first-step gradients for training.
Weights are random and the data synthetic: this measures speed, not model quality.
Everything here runs on the CPU cores.
"""
import argparse
import contextlib
import copy
import json
import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import ops, wcache  # noqa: E402


# ------------------------------------------------------------------------------- models
class Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                   nn.BatchNorm2d(cout))
                     if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(self.b2(self.c2(y)) + self.skip(x))


def resnet10(w):
    return nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
                         Residual(w, w, 1), Residual(w, 2 * w, 2), Residual(2 * w, 4 * w, 2),
                         Residual(4 * w, 8 * w, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(8 * w, 10))


class Block(nn.Module):
    """Pre-norm transformer block written with nn.Linear and SDPA, as most current models are."""

    def __init__(self, d, heads, ff, causal=False):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = (self.qkv(self.n1(x)).reshape(B, T, 3, self.heads, D // self.heads)
                   .permute(2, 0, 3, 1, 4))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class ViT(nn.Module):
    def __init__(self, d=192, heads=3, layers=12):
        super().__init__()
        self.patch = nn.Conv2d(3, d, 16, 16)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, 197, d) * 0.02)
        self.blocks = nn.Sequential(*[Block(d, heads, 4 * d) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 1000)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        return self.head(self.norm(self.blocks(t))[:, 0])


class Encoder(nn.Module):
    def __init__(self, vocab=8000, d=384, heads=6, layers=6, classes=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.Sequential(*[Block(d, heads, 4 * d) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, classes)

    def forward(self, tok):
        return self.head(self.norm(self.blocks(self.emb(tok))).mean(1))


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class LlamaLayer(nn.Module):
    """RMSNorm + attention + SwiGLU. With `past` > 0 it attends over a KV cache of that many
    tokens (random contents), which is the shape of one decoding step."""

    def __init__(self, d, heads, ff, past):
        super().__init__()
        self.heads, hd = heads, d // heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.q, self.k = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.v, self.o = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.gate, self.up = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)
        self.register_buffer("past_k", torch.randn(1, heads, past, hd))
        self.register_buffer("past_v", torch.randn(1, heads, past, hd))

    def forward(self, x):
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = (f(h).reshape(B, T, self.heads, -1).transpose(1, 2)
                   for f in (self.q, self.k, self.v))
        decoding = self.past_k.shape[2] > 0
        if decoding:
            k = torch.cat([self.past_k.expand(B, -1, -1, -1), k], 2)
            v = torch.cat([self.past_v.expand(B, -1, -1, -1), v], 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=not decoding)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class LlamaLike(nn.Module):
    def __init__(self, past, vocab=32000, d=576, heads=9, layers=8, ff=1536):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.Sequential(*[LlamaLayer(d, heads, ff, past) for _ in range(layers)])
        self.norm, self.head = RMSNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, tok):
        x = self.norm(self.layers(self.emb(tok)))
        return self.head(x[:, -1])                      # the next token's logits


class LoRALinear(nn.Module):
    def __init__(self, d, r=8):
        super().__init__()
        self.base = nn.Linear(d, d)
        self.base.requires_grad_(False)
        self.a, self.b = nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


class DLRM(nn.Module):
    def __init__(self, dense=13, cats=8, vocab=10000, d=64):
        super().__init__()
        self.tables = nn.ModuleList([nn.EmbeddingBag(vocab, d, mode="sum") for _ in range(cats)])
        self.bottom = nn.Sequential(nn.Linear(dense, 512), nn.ReLU(), nn.Linear(512, d))
        pairs = (cats + 1) * cats // 2
        self.top = nn.Sequential(nn.Linear(pairs + d, 512), nn.ReLU(), nn.Linear(512, 256),
                                 nn.ReLU(), nn.Linear(256, 2))

    def forward(self, dense, ids):
        v = [self.bottom(dense)] + [t(ids[:, i]) for i, t in enumerate(self.tables)]
        z = torch.stack(v, 1)
        i, j = torch.triu_indices(z.shape[1], z.shape[1], 1)
        return self.top(torch.cat([v[0], (z @ z.transpose(1, 2))[:, i, j]], 1))


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784, 1024), nn.SiLU(), nn.Linear(1024, 1024), nn.SiLU(),
                                 nn.Linear(1024, 64))
        self.dec = nn.Sequential(nn.Linear(32, 1024), nn.SiLU(), nn.Linear(1024, 1024), nn.SiLU(),
                                 nn.Linear(1024, 784))

    def forward(self, x):
        mu, _logvar = self.enc(x).chunk(2, -1)
        return self.dec(mu)                             # no sampling: repeatable


class LSTMModel(nn.Module):
    def __init__(self, h=512):
        super().__init__()
        self.rnn = nn.LSTM(256, h, 2, batch_first=True)
        self.head = nn.Linear(h, 1000)

    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1])


def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 2048), nn.ReLU(), nn.Linear(2048, 2048),
                         nn.ReLU(), nn.Linear(2048, 1024), nn.ReLU(), nn.Linear(1024, 10))


def cnn():
    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))


def ints(*shape, high):
    return torch.randint(0, high, shape)


def classify(classes):
    return lambda out, B: F.cross_entropy(out, torch.arange(B) % classes)


def regress(out, _B):
    return out.float().pow(2).mean()


# key -> (title, build(), inputs(batch), inference batches, training batch or None, loss)
CASES = {
    "linear": ("one Linear 2048->2048", lambda: nn.Linear(2048, 2048),
               lambda B: (torch.randn(B, 2048),), (1, 8, 64), 64, regress),
    "mlp": ("MLP 784-2048-2048-1024-10", mlp, lambda B: (torch.randn(B, 1, 28, 28),),
            (1, 32), 64, classify(10)),
    "cnn": ("CNN 2 conv + 2 fc, 28x28", cnn, lambda B: (torch.randn(B, 1, 28, 28),),
            (1, 32), 64, classify(10)),
    "resnet": ("ResNet-10 (32-256 ch), 32x32", lambda: resnet10(32),
               lambda B: (torch.randn(B, 3, 32, 32),), (1, 16), 16, classify(10)),
    "vit": ("ViT-Tiny/16, 224x224", ViT, lambda B: (torch.randn(B, 3, 224, 224),), (1,), None,
            classify(1000)),
    "encoder": ("Encoder 6L d384, seq 128", Encoder, lambda B: (ints(B, 128, high=8000),),
                (1, 8), 8, classify(4)),
    "llm-decode": ("Llama-like 8L d576, 1 token + 256 cached", lambda: LlamaLike(256),
                   lambda B: (ints(B, 1, high=32000),), (1,), None, regress),
    "llm-prefill": ("Llama-like 8L d576, 128-token prompt", lambda: LlamaLike(0),
                    lambda B: (ints(B, 128, high=32000),), (1,), None, regress),
    "lora": ("LoRA r8 on frozen 4 x 2048", lambda: nn.Sequential(
        *[nn.Sequential(LoRALinear(2048), nn.ReLU()) for _ in range(4)]),
        lambda B: (torch.randn(B, 2048),), (1, 16), 16, regress),
    "dlrm": ("DLRM-like, 8 tables", DLRM,
             lambda B: (torch.randn(B, 13), ints(B, 8, 4, high=10000)), (1, 256), 256,
             classify(2)),
    "vae": ("VAE (MLP, SiLU)", VAE, lambda B: (torch.randn(B, 784),), (1, 64), 64, regress),
    "lstm": ("LSTM 2 x 512, seq 64", LSTMModel, lambda B: (torch.randn(B, 64, 256),), (1,), 8,
             classify(1000)),
}

MODES = ("torch", "f32", "f16", "auto")


# ------------------------------------------------------------------------------- measuring
class Dispatch:
    """Switches between the modes, keeping the thresholds and the weight cache honest."""

    def __init__(self, min_macs):
        self.min_macs = min_macs
        self.auto_macs = {}                              # thread count -> calibrated threshold
        self.current = None

    def calibrate(self, threads):
        ops.MIN_MACS = ops.LINEAR_MIN_MACS = None
        h618_torch.calibrate()
        self.auto_macs[threads] = (ops.MIN_MACS, ops.LINEAR_MIN_MACS)

    @contextlib.contextmanager
    def __call__(self, mode, threads):
        if (mode, threads) != self.current:
            wcache.clear()                               # packed panels differ per precision
            self.current = (mode, threads)
        if mode == "torch":
            yield
            return
        ops.MIN_MACS, ops.LINEAR_MIN_MACS = (self.auto_macs[threads] if mode == "auto"
                                             else (self.min_macs, self.min_macs))
        with h618_torch.fast_mode(precision="f16" if mode == "f16" else "f32"):
            yield


def timed(fn, budget, min_reps=3, max_reps=200):
    out, spent = [], 0.0
    while len(out) < min_reps or (spent < budget and len(out) < max_reps):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        out.append(dt)
        spent += dt
    return out


def rel_diff(x, ref):
    return ((x.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-30)).item()


def flat_grads(model):
    g = [p.grad.detach().flatten().double() for p in model.parameters() if p.grad is not None]
    return torch.cat(g)


def measure(case, phase, batch, modes, threads, dispatch, args):
    """{mode: {"ms": median, "diff": ...}} for one model, phase, batch and thread count."""
    _title, build, make_inputs, _ib, _tb, loss_fn = CASES[case]
    torch.manual_seed(0)
    base = build()
    inputs = make_inputs(batch)
    result = {m: {"times": []} for m in modes}
    steps, reference = {}, None

    for mode in modes:                                   # "torch" first: it is the reference
        if phase == "infer":
            model = base.eval()

            def step(model=model):
                with torch.no_grad():
                    return model(*inputs)
        else:
            model = copy.deepcopy(base).train()
            opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-4)

            def step(model=model, opt=opt):
                opt.zero_grad(set_to_none=True)
                loss_fn(model(*inputs), batch).backward()
                opt.step()
        try:
            with dispatch(mode, threads):
                if phase == "infer":
                    value = step().detach().clone()
                else:                                    # gradients of the very first step
                    loss_fn(model(*inputs), batch).backward()
                    value = flat_grads(model)
            if mode == "torch":
                reference = value
            result[mode]["diff"] = 0.0 if mode == "torch" else rel_diff(value, reference)
            steps[mode] = step
        except Exception as e:  # noqa: BLE001 - one broken mode must not stop the report
            result[mode]["error"] = f"{type(e).__name__}: {e}"

    for _round in range(args.rounds):
        for mode, step in list(steps.items()):
            try:
                with dispatch(mode, threads):
                    step()                               # warm up after the switch (packs)
                    result[mode]["times"] += timed(step, args.budget / args.rounds)
            except Exception as e:  # noqa: BLE001
                result[mode]["error"] = f"{type(e).__name__}: {e}"
                del steps[mode]

    for r in result.values():
        t = r.pop("times")
        if t and "error" not in r:
            r["ms"] = statistics.median(t) * 1e3
            r["reps"] = len(t)
    return result


def temperatures():
    out = []
    for i in range(16):
        try:
            with open(f"/sys/class/thermal/thermal_zone{i}/temp") as f:
                out.append(int(f.read()) / 1000.0)
        except (OSError, ValueError):
            pass
    return max(out) if out else None


def cell(best, base_ms):
    if best is None:
        return "error"
    ms, threads, diff = best
    return f"{ms:.1f} ms ({base_ms / ms:.2f}x) t{threads}"


def best_of(runs, mode):
    found = [(r[mode]["ms"], t, r[mode]["diff"]) for t, r in runs.items() if "ms" in r[mode]]
    return min(found) if found else None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", help="comma separated model keys (see --list)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--phase", default="infer,train")
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--threads", help="comma separated; default: all usable CPUs")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--budget", type=float, default=3.0, help="seconds of timing per cell")
    p.add_argument("--min-macs", type=int, default=16384)
    p.add_argument("--cooldown", type=float, default=2.0, help="pause between rows, seconds")
    p.add_argument("--quick", action="store_true", help="2 rounds, 0.8 s per cell")
    p.add_argument("--json", help="also write every measurement to this file")
    args = p.parse_args()
    if args.list:
        for key, case in CASES.items():
            print(f"  {key:<12} {case[0]}")
        return
    if args.quick:
        args.rounds, args.budget = 2, 0.8
    if not h618_torch.available():
        sys.exit(f"the kernel library did not load: {h618_torch.error()}")
    keys = args.only.split(",") if args.only else list(CASES)
    unknown = [k for k in keys if k not in CASES]
    modes = args.modes.split(",")
    if unknown or any(m not in MODES for m in modes):
        p.error(f"unknown model or mode: {unknown or modes}")
    if "torch" in modes:
        modes.remove("torch")
    modes.insert(0, "torch")
    thread_list = ([int(t) for t in args.threads.split(",")] if args.threads
                   else [h618_torch._lib.default_threads()])
    phases = args.phase.split(",")
    dispatch = Dispatch(args.min_macs)

    info = {"torch": torch.__version__, "build": h618_torch.build_info(),
            "machine": platform.machine(), "threads": thread_list, "min_macs": args.min_macs,
            "mkldnn": torch.backends.mkldnn.is_available(),
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "env": {k: v for k, v in os.environ.items()
                    if k.startswith(("H618_", "OMP_", "GOMP_", "KMP_"))},
            "auto_min_macs": {}, "rows": []}
    print(f"# torch {info['torch']} | {info['build']} | {info['machine']} | "
          f"cpus {info['affinity']} | start {temperatures()} C", flush=True)
    for t in thread_list:
        torch.set_num_threads(t)
        h618_torch.set_threads(t)
        if "auto" in modes:
            dispatch.calibrate(t)
            info["auto_min_macs"][t] = dispatch.auto_macs[t]
            m, lin = dispatch.auto_macs[t]
            print(f"# auto at {t} threads: matmul {ops.describe_threshold(m)}; "
                  f"inference Linear {ops.describe_threshold(lin)}", flush=True)

    for key in keys:
        _title, _build, _inputs, infer_batches, train_batch, _loss = CASES[key]
        todo = [("infer", b) for b in infer_batches if "infer" in phases]
        if train_batch and "train" in phases:
            todo.append(("train", train_batch))
        for phase, batch in todo:
            time.sleep(args.cooldown)
            runs = {}
            for t in thread_list:
                torch.set_num_threads(t)
                h618_torch.set_threads(t)
                try:
                    runs[t] = measure(key, phase, batch, modes, t, dispatch, args)
                except Exception as e:  # noqa: BLE001
                    runs[t] = {m: {"error": repr(e)} for m in modes}
            row = {"model": key, "title": CASES[key][0], "phase": phase, "batch": batch,
                   "temp_after_c": temperatures(), "runs": runs}
            info["rows"].append(row)
            summary = " | ".join(f"{m} " + ", ".join(
                f"t{t}={runs[t][m]['ms']:.2f}ms" if "ms" in runs[t][m]
                else f"t{t}: {runs[t][m].get('error', '?')[:80]}" for t in runs) for m in modes)
            print(f"[{key} {phase} b{batch}] {summary} | {row['temp_after_c']} C", flush=True)
            if args.json:                                # keep what we have if a run dies
                with open(args.json, "w") as f:
                    json.dump(info, f, indent=1)

    ours = [m for m in modes if m != "torch"]
    for phase in phases:
        rows = [r for r in info["rows"] if r["phase"] == phase]
        if not rows:
            continue
        print(f"\n{'Inference' if phase == 'infer' else 'Training step'} "
              "(best thread count per cell; speedup is against the best torch time)\n")
        print("| Model | Batch | torch | " + " | ".join(f"h618 {m}" for m in ours)
              + " | diff f32 / f16 |")
        print("|---|---:|---:|" + "---:|" * len(ours) + "---:|")
        for r in rows:
            base = best_of(r["runs"], "torch")
            if base is None:
                print(f"| {r['title']} | {r['batch']} | error |")
                continue
            cells = [cell(best_of(r["runs"], m), base[0]) for m in ours]
            diffs = []
            for m in ("f32", "f16"):
                b = best_of(r["runs"], m) if m in ours else None
                diffs.append(f"{b[2]:.1e}" if b else "-")
            print(f"| {r['title']} | {r['batch']} | {base[0]:.1f} ms t{base[1]} | "
                  + " | ".join(cells) + " | " + " / ".join(diffs) + " |")
    print("\nBelow 1.00x means the kernels were slower than stock PyTorch for that row.")


if __name__ == "__main__":
    main()
