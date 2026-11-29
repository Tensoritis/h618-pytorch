#!/usr/bin/env python3
"""load_model() must give the model that the ordinary load gives.

    python tests/test_load.py
"""
import copy
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch import nn  # noqa: E402

from h618_torch import load_model, save_checkpoint  # noqa: E402

torch.set_num_threads(4)
_fail = _checks = 0


def check(name, ok, detail=""):
    global _fail, _checks
    _checks += 1
    _fail += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))


class Plain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 64)
        self.out = nn.Linear(64, 50, bias=False)
        self.out.weight = self.emb.weight
        block = nn.Linear(64, 64)
        self.a = block
        self.b = block                                   # one module under two names

    def forward(self, x):
        return self.out(self.b(torch.relu(self.a(self.emb((x.abs() * 10).long() % 50)))))


class Buffer(nn.Module):                                 # non-persistent buffer
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, 64)
        self.register_buffer("scale", torch.arange(1.0, 65.0), persistent=False)

    def forward(self, x):
        return self.lin(x * self.scale)


class Attribute(nn.Module):                              # tensors kept outside parameters/buffers
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, 64)
        self.tables = {"mask": [torch.ones(64, 64).tril()]}

    def forward(self, x):
        return self.lin(x) @ self.tables["mask"][0]


class Eager(nn.Module):                                  # reads a value while being constructed
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, 64)
        self.gain = torch.linspace(0, 1, 5).sum().item()

    def forward(self, x):
        return self.lin(x) * self.gain


class Frozen(Plain):
    def __init__(self):
        super().__init__()
        self.net[0].weight.requires_grad_(False)


def classic(build, path, strict=True):
    torch.manual_seed(5)
    model = build()
    model.load_state_dict(torch.load(path, weights_only=True), strict=strict)
    return model.eval()


def same(a, b, x):
    with torch.no_grad():
        return torch.equal(a(x), b(x))


def description(model):
    return ([(n, str(p.dtype), p.requires_grad, p.is_meta) for n, p in model.named_parameters()],
            [(n, str(b.dtype)) for n, b in model.named_buffers()])


def sharing(model):
    groups = {}
    for name, t in list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False)):
        groups.setdefault(id(t), []).append(name)
    return sorted(tuple(v) for v in groups.values())


def main():
    x = torch.randn(7, 64)
    with tempfile.TemporaryDirectory(dir=".") as folder:
        print("1. the same model as the ordinary load, mapped when that is safe")
        for build, mapped in ((Plain, True), (Tied, True), (Frozen, True),
                              (Buffer, False), (Attribute, False), (Eager, False)):
            torch.manual_seed(0)
            path = os.path.join(folder, f"{build.__name__}.pt")
            torch.save(build().state_dict(), path)
            want = classic(build, path)
            for mmap in (False, True):
                torch.manual_seed(5)
                got = load_model(build, path, mmap=mmap).eval()
                tag = f"{build.__name__:9s} mmap={int(mmap)}"
                ok = (same(got, want, x) and description(got) == description(want) and sharing(got) == sharing(want))
                check(f"{tag} output, dtypes, frozen flags and tied weights", ok)
                check(f"{tag} {'one copy' if mapped else 'falls back to the ordinary load'}",
                      got.h618_load["assigned"] is mapped and got.h618_load["mapped"] is (mmap and mapped),
                      str(got.h618_load["reason"])[:110])

        print("2. checkpoints in other precisions, formats and shapes")
        torch.manual_seed(0)
        source = Plain()
        for dtype in (torch.float16, torch.bfloat16, torch.float64):
            path = os.path.join(folder, "cast.pt")
            torch.save({k: v.to(dtype) if v.is_floating_point() else v for k, v in source.state_dict().items()}, path)
            want = classic(Plain, path)
            for mmap in (False, True):
                got = load_model(Plain, path, mmap=mmap).eval()
                check(f"{str(dtype):15s} checkpoint becomes a float32 model, mmap={int(mmap)}",
                      same(got, want, x) and description(got) == description(want) and got.h618_load["assigned"])
        for build in (Buffer, Attribute):                     # through the fallback
            torch.manual_seed(0)
            path = os.path.join(folder, "cast-fallback.pt")
            torch.save({k: v.half() for k, v in build().state_dict().items()}, path)
            torch.manual_seed(5)
            want = build().eval()
            want.load_state_dict(torch.load(path, weights_only=True))
            torch.manual_seed(5)
            got = load_model(build, path, mmap=True).eval()
            check(f"fp16 checkpoint through the fallback ({build.__name__}) is an ordinary load",
                  same(got, want, x) and description(got) == description(want) and not got.h618_load["assigned"])
        path = os.path.join(folder, "old.pt")
        torch.save(source.state_dict(), path, _use_new_zipfile_serialization=False)
        got = load_model(Plain, path, mmap=True).eval()
        check("old file format is read instead of mapped", same(got, classic(Plain, path), x)
              and not got.h618_load["mapped"], got.h618_load["reason"])
        path = os.path.join(folder, "wrapped.pt")
        torch.save({"model": source.state_dict(), "epoch": 3}, path)
        got = load_model(Plain, path, key="model").eval()
        check("key= picks the state dict out of a wrapper", same(got, source.eval(), x) and got.h618_load["assigned"])

        state = Tied().state_dict()
        state["out.weight"] = state["out.weight"] + 1.0          # disagrees with emb.weight
        path = os.path.join(folder, "disagree.pt")
        torch.save(state, path)
        want = classic(Tied, path)
        got = load_model(Tied, path).eval()
        gaps = {n: float((a.detach() - dict(want.named_parameters())[n].detach()).abs().max()) for n, a in got.named_parameters()}
        with torch.no_grad():
            gap = float((got(x) - want(x)).abs().max())
        check("tied weights that disagree in the file behave as in the ordinary load",
              same(got, want, x) and not got.h618_load["assigned"],
              f"output gap {gap:.2e}, weight gaps {gaps}, assigned {got.h618_load['assigned']}")

        print("3. errors and strict=False")
        state = source.state_dict()
        del state["net.0.bias"]
        path = os.path.join(folder, "partial.pt")
        torch.save(state, path)
        errors = []
        for fn in (lambda: classic(Plain, path), lambda: load_model(Plain, path)):
            try:
                fn()
                errors.append(None)
            except RuntimeError as e:
                errors.append(str(e))
        check("a missing key raises PyTorch's own error", errors[0] is not None and errors[0] == errors[1])
        want = classic(Plain, path, strict=False)
        torch.manual_seed(5)
        got = load_model(Plain, path, strict=False).eval()
        check("strict=False with a missing weight falls back, no meta tensors left",
              not got.h618_load["assigned"] and not any(p.is_meta for p in got.parameters())
              and torch.equal(got.net[0].weight, want.net[0].weight))

        print("4. training a mapped model, and saving over the file it came from")
        path = os.path.join(folder, "train.pt")
        torch.save(source.state_dict(), path)
        original = open(path, "rb").read()
        model = load_model(Plain, path, mmap=True).train()
        reference = copy.deepcopy(source).train()
        for m in (model, reference):
            torch.manual_seed(2)
            opt = torch.optim.AdamW(m.parameters(), lr=0.01)
            for _ in range(3):
                opt.zero_grad()
                m(torch.randn(16, 64)).square().mean().backward()
                opt.step()
        check("training matches an ordinary model exactly",
              all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), reference.state_dict().values())))
        check("training did not change the checkpoint file", open(path, "rb").read() == original)
        untouched = load_model(Plain, path, mmap=True).eval()    # pages still come from the file
        before = {k: v.clone() for k, v in untouched.state_dict().items()}
        save_checkpoint(model.state_dict(), path)
        check("a model mapped from the old file keeps its weights after save_checkpoint()",
              all(torch.equal(before[k], v) for k, v in untouched.state_dict().items()))
        reloaded = load_model(Plain, path, mmap=True)
        check("the new file holds the new weights",
              all(torch.equal(a, b) for a, b in zip(reloaded.state_dict().values(), model.state_dict().values())))
        save_checkpoint(reloaded.state_dict(), path)             # a mapped model over its own file
        again = load_model(Plain, path)
        check("a mapped model can be saved over its own file",
              all(torch.equal(a, b) for a, b in zip(again.state_dict().values(), model.state_dict().values())))
        check("no temporary files are left", not [f for f in os.listdir(folder) if f.endswith(".tmp")])
        try:
            save_checkpoint({"bad": lambda: None}, path)
            failed = False
        except Exception:                                        # noqa: BLE001
            failed = True
        check("a failed save leaves the old file in place",
              failed and torch.equal(load_model(Plain, path).net[0].weight, model.net[0].weight)
              and not [f for f in os.listdir(folder) if f.endswith(".tmp")])

        print("5. plain torch.save() over the loaded file")
        script = ("import sys,torch;sys.path[:0]=[sys.argv[1],sys.argv[1]+'/tests'];"
                  "from test_load import Plain;from h618_torch import load_model;"
                  "torch.manual_seed(0);torch.save(Plain().state_dict(),sys.argv[2]);"
                  "m=load_model(Plain,sys.argv[2],mmap=bool(int(sys.argv[3])));"
                  "keep=m.net[0].weight.detach().clone();torch.save(m.state_dict(),sys.argv[2]);"
                  "n=load_model(Plain,sys.argv[2]);"
                  "print('same weights', torch.equal(n.net[0].weight, keep))")
        for mmap in (0, 1):
            run = subprocess.run([sys.executable, "-c", script, ROOT, os.path.join(folder, "inplace.pt"), str(mmap)],
                                 capture_output=True, text=True, timeout=300)
            tail = (run.stdout + run.stderr).strip().splitlines()[-1:] or [""]
            if mmap:
                print(f"     mmap=True, for the record (not scored): exit code {run.returncode} {tail[0][:150]}")
            else:
                check("with the default mmap=False it is safe", run.returncode == 0 and tail[0] == "same weights True",
                      f"exit {run.returncode}: {tail[0][:120]}")

    print(f"{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
