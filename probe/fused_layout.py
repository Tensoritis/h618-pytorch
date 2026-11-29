"""Exactly when is fused=True wrong on CPU? Vary the parameter and gradient layouts separately,
use real autograd gradients, and check whether memory outside a view is overwritten.

    python fused_layout.py            # plain stock PyTorch, no h618_torch needed
"""
import torch
from torch import nn

torch.set_num_threads(4)
print("torch", torch.__version__)

OPTS = {"SGD": (torch.optim.SGD, dict(lr=0.1, momentum=0.9)), "Adam": (torch.optim.Adam, dict(lr=0.1)),
        "AdamW": (torch.optim.AdamW, dict(lr=0.1)), "Adagrad": (torch.optim.Adagrad, dict(lr=0.1))}


def step_once(cls, kw, param, grad, fused):
    param.grad = grad
    opt = cls([param], **kw, **({"fused": True} if fused else {}))
    for _ in range(3):
        opt.step()
    return param.detach().contiguous().clone()


def param_and_base(kind):
    torch.manual_seed(0)
    if kind == "contiguous":
        base = torch.randn(4, 6, 5, 7)
        return base, base
    if kind == "channels_last":
        base = torch.randn(4, 6, 5, 7).to(memory_format=torch.channels_last)
        return base, base
    if kind == "transposed":
        base = torch.randn(30, 40)
        return base.t(), base
    base = torch.randn(40, 60)                      # "strided": every second element of a bigger tensor
    return base[::2, ::2], base


for kind in ("contiguous", "channels_last", "transposed", "strided"):
    for grad_kind in ("same strides as param", "contiguous"):
        for name, (cls, kw) in OPTS.items():
            results = []
            for fused in (False, True):
                view, base = param_and_base(kind)
                param = view.detach().requires_grad_()
                torch.manual_seed(1)
                values = torch.randn(view.shape)
                if grad_kind == "contiguous":
                    grad = values.contiguous()
                else:
                    grad = torch.empty_like(view, memory_format=torch.preserve_format)
                    if grad.stride() != view.stride():          # empty_like compacts a gappy view
                        grad = torch.empty_like(base)[::2, ::2] if kind == "strided" else grad
                    grad.copy_(values)
                same = grad.stride() == param.stride()
                before = base.detach().clone()
                out = step_once(cls, kw, param, grad, fused)
                outside = 0
                if kind == "strided":                           # elements of the base the view does not cover
                    mask = torch.ones_like(base, dtype=torch.bool)
                    mask[::2, ::2] = False
                    outside = int((base.detach()[mask] != before[mask]).sum())
                results.append((out, outside))
            (a, _), (b, outside) = results
            diff = ((a - b).abs().max() / a.abs().max()).item()
            verdict = "OK " if diff < 1e-5 and not outside else "BAD"
            extra = f"  wrote {outside} elements OUTSIDE the parameter" if outside else ""
            print(f"{verdict} param {kind:13s} grad {grad_kind:21s} (strides equal: {str(same):5s}) {name:7s} "
                  f"max diff {diff:.1e}{extra}", flush=True)

print("--- real autograd gradients on a channels_last convolution model")
for fmt in ("contiguous", "channels_last"):
    for name, (cls, kw) in OPTS.items():
        outs, layouts = [], None
        for fused in (False, True):
            torch.manual_seed(0)
            model = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                                  nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.Conv2d(16, 32, 1), nn.ReLU(),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))
            x = torch.randn(8, 3, 32, 32)
            if fmt == "channels_last":
                model = model.to(memory_format=torch.channels_last)
                x = x.contiguous(memory_format=torch.channels_last)
            target = torch.arange(8) % 10
            opt = cls(model.parameters(), **dict(kw, lr=0.01), **({"fused": True} if fused else {}))
            for _ in range(5):
                opt.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(model(x), target).backward()
                if fused and layouts is None:
                    layouts = sum(p.grad.stride() != p.stride() for p in model.parameters())
                opt.step()
            outs.append(torch.cat([p.detach().contiguous().flatten() for p in model.parameters()]))
        diff = ((outs[0] - outs[1]).abs().max() / outs[0].abs().max()).item()
        print(f"{'OK ' if diff < 1e-4 else 'BAD'} {fmt:13s} {name:7s} grads with strides unlike their param: "
              f"{layouts}  max diff after 5 steps {diff:.1e}", flush=True)
