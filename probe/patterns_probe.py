"""Model types and model-code patterns not covered by the earlier sweeps. Every alternative
is printed with its time and, where it should compute the same thing, its difference.

    python patterns_probe.py <repo> <part>...
parts: ops mha lmhead lmtrain embed rnn unet mobiletrain graph ensemble lora
"""
import copy
import os
import resource
import signal
import statistics
import subprocess
import sys
import time

from more_probe import cool, timed


def onednn(flag):
    import torch
    torch.backends.mkldnn.enabled = flag


def rel(a, b):
    return ((a - b).double().norm() / b.double().norm().clamp_min(1e-30)).item()


def available_mb():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) // 1024 for line in f if line.startswith("MemAvailable"))


def run_guarded(command, timeout, floor_mb=130):
    """Run one part. It is stopped if the board gets short of memory: on 1 GB, running out
    can take the SSH session down with it. It also volunteers itself to the OOM killer."""
    def volunteer():
        os.setpgrp()                    # so that its own helper processes stop with it
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("800")
    child = subprocess.Popen(command, preexec_fn=volunteer)
    start = time.time()
    while child.poll() is None:
        free = available_mb()
        why = (f"only {free} MB free" if free < floor_mb else
               "timed out" if time.time() - start > timeout else None)
        if why:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            print(f"== stopped by the guard: {why}", flush=True)
        time.sleep(0.2)
    return child.returncode


def row(tag, label, ms, extra=""):
    print(f"{tag:10s} {label:62s} {ms:10.2f} ms  {extra}", flush=True)


def both(tag, label, fn, seconds=0.8):
    """fn timed with oneDNN on and off."""
    out = []
    for flag in (True, False):
        onednn(flag)
        cool()
        try:
            ms = timed(fn, seconds=seconds, least=3, warm=1)
            row(tag, f"{label}  [oneDNN {'on' if flag else 'off'}]", ms)
        except Exception as error:  # noqa: BLE001
            ms = None
            print(f"{tag:10s} {label} [oneDNN {flag}] failed: {type(error).__name__}: {str(error)[:100]}", flush=True)
        out.append(ms)
    onednn(True)
    return out


def step_fn(model, loss, opt):
    def step():
        opt.zero_grad(set_to_none=True)
        loss(model).backward()
        opt.step()
    return step


def ops():
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    x = torch.randn(16, 128, 512)                       # 1M elements
    img = torch.randn(4, 64, 64, 64)
    weight, bias = torch.ones(512), torch.zeros(512)
    cases = {
        "add (for scale)": lambda: x + 1.0,
        "relu": lambda: F.relu(x),
        "gelu": lambda: F.gelu(x),
        "gelu approximate=tanh": lambda: F.gelu(x, approximate="tanh"),
        "silu": lambda: F.silu(x),
        "mish": lambda: F.mish(x),
        "tanh": lambda: torch.tanh(x),
        "sigmoid": lambda: torch.sigmoid(x),
        "exp": lambda: torch.exp(x),
        "hardswish": lambda: F.hardswish(x),
        "elu": lambda: F.elu(x),
        "softmax last dim": lambda: F.softmax(x, -1),
        "log_softmax last dim": lambda: F.log_softmax(x, -1),
        "layer_norm": lambda: F.layer_norm(x, (512,), weight, bias),
        "rms_norm built-in": lambda: F.rms_norm(x, (512,), weight),
        "rms_norm as written in most LLM code": lambda: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * weight,
        "group_norm 8 groups, NCHW": lambda: F.group_norm(img, 8),
        "batch_norm eval, NCHW": lambda: F.batch_norm(img, torch.zeros(64), torch.ones(64), training=False),
        "interpolate nearest x2": lambda: F.interpolate(img, scale_factor=2.0, mode="nearest"),
        "interpolate bilinear x2": lambda: F.interpolate(img, scale_factor=2.0, mode="bilinear", align_corners=False),
        "max_pool2d 2": lambda: F.max_pool2d(img, 2),
        "adaptive_avg_pool2d 1": lambda: F.adaptive_avg_pool2d(img, 1),
    }
    with torch.inference_mode():
        for name, fn in cases.items():
            both("OPS", name, fn, 0.4)
        print("OPS gelu tanh approximation: max abs difference", (F.gelu(x) - F.gelu(x, approximate="tanh")).abs().max().item())


def mha():
    import torch
    from torch import nn
    torch.manual_seed(0)
    for dim, heads, seq, batch in ((256, 8, 128, 1), (256, 8, 128, 8), (384, 6, 512, 1), (128, 4, 32, 32)):
        attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        x = torch.randn(batch, seq, dim)
        attn.eval()
        with torch.inference_mode():
            label = f"MultiheadAttention d{dim} L{seq} b{batch} infer"
            for need in (True, False):
                both("MHA", f"{label} need_weights={need}", lambda: attn(x, x, x, need_weights=need))
            print(f"MHA diff {rel(attn(x, x, x, need_weights=False)[0], attn(x, x, x)[0]):.1e}")
        attn.train()
        x.requires_grad_(True)
        for need in (True, False):
            both("MHA", f"{label.replace('infer', 'backward')} need_weights={need}",
                 lambda: attn(x, x, x, need_weights=need)[0].square().mean().backward())


def lmhead():
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.manual_seed(0)
    for dim, vocab, seq, batch in ((576, 32000, 128, 1), (576, 32000, 512, 1)):
        head = nn.Linear(dim, vocab, bias=False).eval()
        h = torch.randn(batch, seq, dim)
        with torch.inference_mode():
            label = f"lm_head d{dim} vocab{vocab} L{seq} b{batch}"
            both("LMHEAD", f"{label} all positions, then take last", lambda: head(h)[:, -1])
            both("LMHEAD", f"{label} last position only", lambda: head(h[:, -1:])[:, -1])
            print(f"LMHEAD diff {rel(head(h[:, -1:])[:, -1], head(h)[:, -1]):.1e}")


def lmtrain():
    import torch
    from torch import nn
    import torch.nn.functional as F
    dim, vocab, seq, batch = 256, 32000, 128, 2
    torch.manual_seed(0)
    head = nn.Linear(dim, vocab, bias=False)
    h = torch.randn(batch, seq, dim, requires_grad=True)
    for keep in (0.25, 0.75, 1.0):
        labels = torch.randint(0, vocab, (batch, seq))
        labels[torch.rand(batch, seq) >= keep] = -100

        def full():
            return F.cross_entropy(head(h).view(-1, vocab), labels.view(-1))

        def masked():
            m = labels != -100
            return F.cross_entropy(head(h[m]), labels[m])
        for name, fn in (("every position", full), ("labelled positions only", masked)):
            both("LMHEAD", f"loss+backward, {int(keep * 100)}% labelled, {name}", lambda: fn().backward(), 1.5)
        results = []
        for fn in (full, masked):
            head.zero_grad()
            h.grad = None
            value = fn()
            value.backward()
            results.append((value.detach(), head.weight.grad.clone(), h.grad.clone()))
        print("LMHEAD diff loss %.1e weight grad %.1e input grad %.1e" % tuple(rel(b, a) for a, b in zip(*results)))


def embed_one(vocab, dim, optimizer, sparse):
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.set_num_threads(4)
    torch.manual_seed(0)

    class Rec(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim, sparse=sparse)
            self.top = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, ids):
            return self.top(self.emb(ids).mean(1)).squeeze(-1)

    model = Rec()
    gen = torch.Generator().manual_seed(1)
    data = [(torch.randint(0, vocab, (256, 8), generator=gen), torch.rand(256, generator=gen).round()) for _ in range(8)]
    dense_params = [p for n, p in model.named_parameters() if not n.startswith("emb.")]
    if optimizer == "sgd":
        opts = [torch.optim.SGD(model.parameters(), lr=0.1)]
    elif sparse:
        opts = [torch.optim.SparseAdam(list(model.emb.parameters()), lr=1e-3), torch.optim.Adam(dense_params, lr=1e-3)]
    else:
        opts = [torch.optim.Adam(model.parameters(), lr=1e-3)]
    count = [0]

    def step():
        ids, y = data[count[0] % 8]
        count[0] += 1
        for o in opts:
            o.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(model(ids), y).backward()
        for o in opts:
            o.step()
    for flag in (True, False):
        onednn(flag)
        cool()
        ms = timed(step, seconds=1.5, least=3, warm=2)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        row("EMBED", f"vocab {vocab} d{dim} {optimizer} sparse={sparse} [oneDNN {'on' if flag else 'off'}]", ms, f"peak {peak} MB")
    if optimizer == "sgd" and sparse:              # dense and sparse from the same start
        onednn(False)
        del model, opts
        results = []
        for use_sparse in (False, True):
            sparse = use_sparse
            torch.manual_seed(0)
            m = Rec()
            o = torch.optim.SGD(m.parameters(), lr=0.1)
            for ids, y in data * 2:
                o.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(m(ids), y).backward()
                o.step()
            results.append(m.state_dict())
        print("EMBED sparse vs dense SGD after 16 steps: largest weight difference",
              max((results[0][k] - results[1][k]).abs().max().item() for k in results[0]), flush=True)


def embed():
    for vocab, dim in ((100000, 64), (200000, 64)):
        for optimizer in ("sgd", "adam"):
            for sparse in (False, True):
                # table, gradient and Adam's two states are each vocab * dim floats; the
                # SGD check holds two models. PyTorch itself takes about 250 MB.
                need = 250 + 6 * vocab * dim * 4 // 2**20
                if available_mb() < need + 150:
                    print(f"EMBED skipped vocab {vocab}: {available_mb()} MB free, wants {need + 150} MB", flush=True)
                    continue
                subprocess.run([sys.executable, os.path.abspath(__file__), REPO, "embed-one", str(vocab), str(dim),
                                optimizer, str(int(sparse))], timeout=600)


def rnn():
    import torch
    from torch import nn
    for name, make, seq, feat, batch in (
            ("GRU 2x512", lambda: nn.GRU(256, 512, 2, batch_first=True), 64, 256, 1),
            ("GRU 1x128 (keyword spotting)", lambda: nn.GRU(40, 128, 1, batch_first=True), 101, 40, 1),
            ("GRU 2x256 bidirectional", lambda: nn.GRU(64, 256, 2, batch_first=True, bidirectional=True), 128, 64, 4),
            ("RNN tanh 2x256", lambda: nn.RNN(64, 256, 2, batch_first=True), 128, 64, 4),
            ("LSTM 1x64 (time series)", lambda: nn.LSTM(8, 64, 1, batch_first=True), 96, 8, 1)):
        torch.manual_seed(0)
        model = make().eval()
        x = torch.randn(batch, seq, feat)
        with torch.inference_mode():
            onednn(True)
            ref = model(x)[0]
            both("RNN", f"{name} b{batch} infer", lambda: model(x))
            onednn(False)
            print(f"RNN diff oneDNN off {rel(model(x)[0], ref):.1e}")
            onednn(True)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        x32 = torch.randn(32, seq, feat)
        both("RNN", f"{name} b32 train step", step_fn(model, lambda m: m(x32)[0].square().mean(), opt))


def _unet(torch, nn, transpose):
    F = nn.functional

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU(),
                             nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())

    class UNet(nn.Module):
        def __init__(self, c=32):
            super().__init__()
            self.d1, self.d2, self.d3 = block(3, c), block(c, 2 * c), block(2 * c, 4 * c)
            self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2) if transpose else nn.Conv2d(4 * c, 2 * c, 3, 1, 1)
            self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2) if transpose else nn.Conv2d(2 * c, c, 3, 1, 1)
            self.m2, self.m1 = block(4 * c, 2 * c), block(2 * c, c)
            self.out = nn.Conv2d(c, 3, 1)

        def up(self, layer, x):
            return layer(x) if transpose else layer(F.interpolate(x, scale_factor=2.0, mode="nearest"))

        def forward(self, x):
            a = self.d1(x)
            b = self.d2(F.max_pool2d(a, 2))
            c = self.d3(F.max_pool2d(b, 2))
            b = self.m2(torch.cat([self.up(self.u2, c), b], 1))
            a = self.m1(torch.cat([self.up(self.u1, b), a], 1))
            return self.out(a)
    return UNet()


def _vision(tag, name, model, x_infer, x_train):
    """Memory format x oneDNN, inference and training; outputs compared with the default."""
    import torch
    with torch.inference_mode():
        onednn(True)
        ref = model.eval()(x_infer)
    for fmt, label in ((torch.contiguous_format, "contiguous"), (torch.channels_last, "channels_last")):
        torch.manual_seed(0)
        m = copy.deepcopy(model).to(memory_format=fmt).eval()
        xi, xt = x_infer.contiguous(memory_format=fmt), x_train.contiguous(memory_format=fmt)
        with torch.inference_mode():
            both(tag, f"{name} {label} infer b{len(xi)}", lambda: m(xi), 1.5)
            for flag in (True, False):
                onednn(flag)
                print(f"{tag} diff {label} oneDNN {flag}: {rel(m(xi), ref):.1e}")
        m.train()
        opt = torch.optim.SGD(m.parameters(), lr=1e-3, momentum=0.9)
        both(tag, f"{name} {label} train step b{len(xt)}", step_fn(m, lambda mm: mm(xt).square().mean(), opt), 2.0)


def unet():
    import torch
    from torch import nn
    for transpose in (False, True):
        torch.manual_seed(0)
        model = _unet(torch, nn, transpose)
        _vision("UNET", "U-Net 64px " + ("ConvTranspose" if transpose else "upsample+conv"), model,
                torch.randn(1, 3, 64, 64), torch.randn(4, 3, 64, 64))


def mobiletrain():
    import torch
    from torch import nn
    from sweep import extra_models
    torch.manual_seed(0)
    model = extra_models(torch, nn)["mobilenet"][0]()
    _vision("MOBILE", "MobileNet-like 96px", model, torch.randn(1, 3, 96, 96), torch.randn(8, 3, 96, 96))


def graph():
    import torch
    from torch import nn
    torch.manual_seed(0)
    for nodes, edges, feat in ((20000, 200000, 64), (5000, 100000, 128)):
        src, dst = torch.randint(0, nodes, (edges,)), torch.randint(0, nodes, (edges,))
        values = torch.rand(edges)
        coo = torch.sparse_coo_tensor(torch.stack([dst, src]), values, (nodes, nodes)).coalesce()
        csr = coo.to_sparse_csr()
        x = torch.randn(nodes, feat)
        tag, label = "GRAPH", f"{nodes} nodes {edges} edges d{feat}"
        scatter = lambda h: torch.zeros(nodes, feat).index_add(0, dst, h.index_select(0, src) * values[:, None])
        ref = torch.sparse.mm(coo, x)
        forms = {"index_select + index_add": scatter, "sparse COO mm": lambda h: torch.sparse.mm(coo, h),
                 "sparse CSR mm": lambda h: torch.sparse.mm(csr, h)}
        for name, fn in forms.items():
            both(tag, f"{label} {name} forward", lambda: fn(x))
            print(f"GRAPH diff {name}: {rel(fn(x), ref):.1e}")
        w = nn.Parameter(torch.randn(feat, feat) / feat ** 0.5)
        want = None
        for name, fn in forms.items():
            def run():
                w.grad = None
                fn(x @ w).square().mean().backward()
            both(tag, f"{label} {name} forward+backward", run)
            try:
                run()
                want = w.grad.clone() if want is None else want
                print(f"GRAPH grad diff {name}: {rel(w.grad, want):.1e}")
            except Exception as error:  # noqa: BLE001
                print(f"GRAPH {name} backward failed: {str(error)[:100]}")


def ensemble():
    import torch
    from torch import nn
    from torch.func import functional_call, stack_module_state
    torch.manual_seed(0)
    for n, width, batch in ((8, 64, 1), (32, 64, 1), (32, 64, 64), (8, 512, 16)):
        make = lambda: nn.Sequential(nn.Linear(32, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 4))
        models = [make().eval() for _ in range(n)]
        x = torch.randn(batch, 32)
        params, buffers = stack_module_state(models)
        base = copy.deepcopy(models[0]).to("meta")
        vm = torch.vmap(lambda p, b, data: functional_call(base, (p, b), (data,)), in_dims=(0, 0, None))
        w = [(params[f"{i}.weight"].detach(), params[f"{i}.bias"].detach()) for i in (0, 2, 4)]

        def batched():
            h = x.expand(n, -1, -1)
            for k, (weight, bias) in enumerate(w):
                h = torch.baddbmm(bias[:, None, :], h, weight.transpose(1, 2))
                if k < 2:
                    h = torch.relu(h)
            return h
        with torch.inference_mode():
            ref = torch.stack([m(x) for m in models])
            label = f"{n} MLPs w{width} b{batch}"
            for name, fn in (("one after another", lambda: torch.stack([m(x) for m in models])),
                             ("torch.vmap", lambda: vm(params, buffers, x)), ("stacked weights + baddbmm", batched)):
                both("ENSEMBLE", f"{label} {name}", fn)
                print(f"ENSEMBLE diff {name}: {rel(fn(), ref):.1e}")


def lora():
    import torch
    from torch import nn

    class LoRA(nn.Module):
        def __init__(self, i, o, r):
            super().__init__()
            self.base = nn.Linear(i, o)
            self.a = nn.Linear(i, r, bias=False)
            self.b = nn.Linear(r, o, bias=False)

        def forward(self, x):
            return self.base(x) + self.b(self.a(x))

    class Merged(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.lin = copy.deepcopy(m.base)
            with torch.no_grad():
                self.lin.weight += m.b.weight @ m.a.weight

        def forward(self, x):
            return self.lin(x)

    for width, rank, batch in ((576, 8, 1), (576, 64, 1), (2048, 8, 1), (2048, 64, 1), (576, 8, 128)):
        torch.manual_seed(0)
        layers = [LoRA(width, width, rank) for _ in range(8)]
        plain = nn.Sequential(*[nn.Sequential(l, nn.ReLU()) for l in layers]).eval()
        merged = nn.Sequential(*[nn.Sequential(Merged(l), nn.ReLU()) for l in layers]).eval()
        x = torch.randn(batch, width)
        with torch.inference_mode():
            for name, m in (("adapters separate", plain), ("adapters merged", merged)):
                both("LORA", f"8 layers w{width} r{rank} b{batch} {name}", lambda: m(x))
            print(f"LORA diff {rel(merged(x), plain(x)):.1e}")


PARTS = {f.__name__: f for f in (ops, mha, lmhead, lmtrain, embed, rnn, unet, mobiletrain, graph, ensemble, lora)}

if __name__ == "__main__":
    REPO = os.path.abspath(sys.argv[1])
    sys.path[:0] = [REPO, os.path.join(REPO, "bench"), os.path.join(REPO, "probe")]
    if sys.argv[2] == "embed-one":
        embed_one(int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], bool(int(sys.argv[6])))
    elif len(sys.argv) == 3:
        import torch
        torch.set_num_threads(4)
        PARTS[sys.argv[2]]()
    else:                                   # one process per part
        for part in sys.argv[2:]:
            print(f"== {part}  ({available_mb()} MB free)", flush=True)
            code = run_guarded([sys.executable, os.path.abspath(__file__), REPO, part], 1200)
            if code:
                print(f"== {part} exited with {code}", flush=True)
