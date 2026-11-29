"""Where can PyTorch's fused CPU optimizers go wrong, and what does fast checkpoint loading break?

Every case runs the default implementation and fused=True from the same start with the same
gradients, in float32, and compares both with the default implementation run in float64.
"""
import copy
import tempfile
import traceback

import torch
from torch import nn

torch.set_num_threads(4)


def run(cls, kw, make, steps=6, fused=False, dtype=torch.float32, sched=False):
    torch.manual_seed(0)
    params = make(dtype)
    opt = cls(params, **kw, **({"fused": True} if fused else {}))
    plist = [p for g in opt.param_groups for p in g["params"]]
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 2, 0.5) if sched else None
    g = torch.Generator().manual_seed(7)
    for step in range(steps):
        for i, p in enumerate(plist):
            if i == 1 and step % 2:            # a parameter that sometimes has no gradient
                p.grad = None
                continue
            grad = torch.randn(p.shape, generator=g, dtype=torch.float64).to(dtype)
            p.grad = grad.to(torch.complex64) if p.is_complex() else grad
        opt.step()
        if scheduler:
            scheduler.step()
    return [p.detach().contiguous().clone() for p in plist]


def plain(shapes):
    return lambda dtype: [torch.randn(s).to(dtype).requires_grad_() for s in shapes]


def channels_last(dtype):
    return [torch.randn(8, 16, 12, 10).to(dtype).to(memory_format=torch.channels_last).requires_grad_(),
            torch.randn(33).to(dtype).requires_grad_()]


def transposed(dtype):
    return [torch.randn(70, 90).to(dtype).t().detach().requires_grad_(), torch.randn(5).to(dtype).requires_grad_()]


def strided(dtype):
    return [torch.randn(80, 90).to(dtype)[::2, 1::3].detach().requires_grad_(), torch.randn(5).to(dtype).requires_grad_()]


def groups(dtype):
    a = [torch.randn(300, 200).to(dtype).requires_grad_(), torch.randn(7).to(dtype).requires_grad_()]
    b = [torch.randn(1000).to(dtype).requires_grad_()]
    return [{"params": a}, {"params": b, "lr": 0.05, "weight_decay": 0.2}]


LAYOUTS = {"plain": plain([(513, 257), (7,), (1,), (3, 5, 7)]), "scalar+empty": plain([(), (0,), (5,)]),
           "channels_last": channels_last, "transposed": transposed, "strided": strided, "param-groups": groups}
OPTS = {
    "sgd": (torch.optim.SGD, dict(lr=0.01)),
    "sgd-mom": (torch.optim.SGD, dict(lr=0.01, momentum=0.9)),
    "sgd-nesterov-wd": (torch.optim.SGD, dict(lr=0.01, momentum=0.9, nesterov=True, weight_decay=0.01)),
    "sgd-damp-max": (torch.optim.SGD, dict(lr=0.01, momentum=0.8, dampening=0.3, maximize=True)),
    "adam": (torch.optim.Adam, dict(lr=0.01)),
    "adam-wd-amsgrad": (torch.optim.Adam, dict(lr=0.01, weight_decay=0.01, amsgrad=True)),
    "adam-max": (torch.optim.Adam, dict(lr=0.01, maximize=True, betas=(0.8, 0.95), eps=1e-6)),
    "adamw": (torch.optim.AdamW, dict(lr=0.01, weight_decay=0.1)),
    "adamw-amsgrad": (torch.optim.AdamW, dict(lr=0.01, amsgrad=True)),
    "adagrad": (torch.optim.Adagrad, dict(lr=0.01, weight_decay=0.01)),
}


def err(a, b):
    worst = 0.0
    for x, y in zip(a, b):
        if x.numel():
            worst = max(worst, ((x.double() - y.double()).abs().max() / y.double().abs().max().clamp_min(1e-12)).item())
    return worst


for name, (cls, kw) in OPTS.items():
    for layout, make in LAYOUTS.items():
        for sched in ((False, True) if layout == "param-groups" else (False,)):
            tag = f"{name:16s} {layout:13s}{'+sched' if sched else ''}"
            try:
                truth = run(cls, kw, make, dtype=torch.float64, sched=sched)
                base = run(cls, kw, make, sched=sched)
                fast = run(cls, kw, make, fused=True, sched=sched)
                eb, ef = err(base, truth), err(fast, truth)
                flag = "OK " if ef <= max(3 * eb, 2e-6) else "BAD"
                print(f"{flag} {tag:36s} error default {eb:.1e}  fused {ef:.1e}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"ERR {tag:36s} {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)

print("--- other dtypes, sparse, and which optimizers take fused= on CPU")
for dtype in (torch.float64, torch.bfloat16, torch.float16, torch.complex64):
    for name in ("sgd-mom", "adamw"):
        cls, kw = OPTS[name]
        try:
            make = plain([(50, 40), (9,)])
            base = run(cls, kw, make, dtype=dtype)
            fast = run(cls, kw, make, dtype=dtype, fused=True)
            worst = max(((a - b).abs().max() / a.abs().max()).item() for a, b in zip(base, fast))
            print(f"dtype {str(dtype):16s} {name:8s} fused vs default {worst:.1e}")
        except Exception as e:  # noqa: BLE001
            print(f"dtype {str(dtype):16s} {name:8s} {type(e).__name__}: {str(e).splitlines()[0][:120]}")
for cname in ("SGD", "Adam", "AdamW", "Adagrad", "RMSprop", "NAdam", "RAdam", "Adamax", "Adadelta", "ASGD", "Muon"):
    cls = getattr(torch.optim, cname, None)
    if cls is None:
        continue
    try:
        p = torch.randn(4, 4, requires_grad=True)
        p.grad = torch.ones_like(p)
        cls([p], lr=0.01, fused=True).step()
        print(f"fused= accepted by {cname}")
    except Exception as e:  # noqa: BLE001
        print(f"fused= refused by {cname}: {type(e).__name__}: {str(e).splitlines()[0][:100]}")
emb = nn.Embedding(100, 8, sparse=True)
emb(torch.tensor([1, 2, 3])).sum().backward()
try:
    torch.optim.SGD(emb.parameters(), lr=0.1, fused=True).step()
    print("sparse grad with fused SGD: ran, row 1 moved:", bool(emb.weight.grad is not None))
except Exception as e:  # noqa: BLE001
    print(f"sparse grad with fused SGD: {type(e).__name__}: {str(e).splitlines()[0][:120]}")

print("--- switching an existing optimizer, and checkpoints")
for name in ("sgd-mom", "adamw", "adagrad"):
    cls, kw = OPTS[name]
    for after in (0, 3):
        try:
            def go(switch):
                torch.manual_seed(0)
                params = [torch.randn(300, 200, requires_grad=True), torch.randn(11, requires_grad=True)]
                opt = cls(params, **kw)
                g = torch.Generator().manual_seed(3)
                for step in range(7):
                    if switch and step == after:
                        for group in opt.param_groups:
                            group["fused"], group["foreach"] = True, False
                    for p in params:
                        p.grad = torch.randn(p.shape, generator=g)
                    opt.step()
                return [p.detach().clone() for p in params], opt
            a, _ = go(False)
            b, opt = go(True)
            print(f"switch {name:8s} after {after} steps: diff {err(b, a):.1e}  step state "
                  f"{[type(s.get('step')).__name__ + ':' + str(getattr(s.get('step'), 'dtype', '')) for s in opt.state.values()][:1]}")
        except Exception as e:  # noqa: BLE001
            print(f"switch {name:8s} after {after} steps: {type(e).__name__}: {str(e).splitlines()[0][:150]}")
    p = torch.randn(10, requires_grad=True)
    p.grad = torch.ones(10)
    old = cls([p], **kw)
    old.step()
    saved = copy.deepcopy(old.state_dict())
    new = cls([p], **kw, fused=True)
    new.load_state_dict(saved)
    print(f"load a default {name} checkpoint into a fused one -> fused={new.param_groups[0].get('fused')}")

print("--- fast loading traps (torch.device('meta') + mmap + assign=True)")


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 16)
        self.out = nn.Linear(16, 50, bias=False)
        self.out.weight = self.emb.weight
        self.register_buffer("scale", torch.arange(16.0), persistent=False)
        self.mask = torch.ones(16)               # a tensor kept as a plain attribute

    def forward(self, x):
        return self.out(self.emb(x) * self.scale * self.mask)


with tempfile.TemporaryDirectory(dir=".") as d:
    torch.manual_seed(0)
    source = Tied()
    source.emb.weight.requires_grad_(False)
    torch.save(source.state_dict(), f"{d}/t.pt")
    with torch.device("meta"):
        m = Tied()
    m.emb.weight.requires_grad_(False)
    print("tied before load:", m.out.weight is m.emb.weight)
    m.load_state_dict(torch.load(f"{d}/t.pt", mmap=True, weights_only=True), assign=True)
    print("tied after load:", m.out.weight is m.emb.weight, "| frozen kept:", not m.emb.weight.requires_grad,
          "| non-persistent buffer still meta:", m.scale.is_meta, "| plain tensor attribute still meta:", m.mask.is_meta)
    half = {k: v.half() for k, v in source.state_dict().items()}
    torch.save(half, f"{d}/h.pt")
    with torch.device("meta"):
        m = Tied()
    m.load_state_dict(torch.load(f"{d}/h.pt", mmap=True, weights_only=True), assign=True)
    print("fp16 checkpoint with assign=True leaves dtype:", m.emb.weight.dtype)
    lin = nn.Linear(64, 64)
    torch.save(lin.state_dict(), f"{d}/l.pt")
    other = nn.Linear(64, 64)
    other.load_state_dict(torch.load(f"{d}/l.pt", mmap=True, weights_only=True), assign=True)
    before = open(f"{d}/l.pt", "rb").read()
    with torch.no_grad():
        other.weight.add_(1.0)
    print("writing to a mapped weight leaves the file unchanged:", open(f"{d}/l.pt", "rb").read() == before)
