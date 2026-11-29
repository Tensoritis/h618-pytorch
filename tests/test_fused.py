#!/usr/bin/env python3
"""fuse_optimizer() must give the ordinary optimizer's answer, including where fused=True does not.

    python tests/test_fused.py

The reference is PyTorch's ordinary implementation run in float64.
"""
import copy
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch import nn  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import fuse_optimizer, fused_stats, unfuse_optimizer  # noqa: E402

torch.set_num_threads(4)
_fail = _checks = 0


def check(name, ok, detail=""):
    global _fail, _checks
    _checks += 1
    _fail += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))


def distance(got, want):
    worst = 0.0
    for a, b in zip(got, want):
        if a.numel():
            worst = max(worst, ((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-12)).item())
    return worst


OPTS = {
    "sgd": (torch.optim.SGD, dict(lr=0.01)),
    "sgd-momentum": (torch.optim.SGD, dict(lr=0.01, momentum=0.9)),
    "sgd-nesterov-wd": (torch.optim.SGD, dict(lr=0.01, momentum=0.9, nesterov=True, weight_decay=0.01)),
    "sgd-damp-max": (torch.optim.SGD, dict(lr=0.01, momentum=0.8, dampening=0.3, maximize=True)),
    "adam": (torch.optim.Adam, dict(lr=0.01)),
    "adam-wd-amsgrad": (torch.optim.Adam, dict(lr=0.01, weight_decay=0.01, amsgrad=True)),
    "adamw": (torch.optim.AdamW, dict(lr=0.01, weight_decay=0.1)),
    "adamw-amsgrad-max": (torch.optim.AdamW, dict(lr=0.01, amsgrad=True, maximize=True)),
    "adagrad": (torch.optim.Adagrad, dict(lr=0.01, weight_decay=0.01)),
}


def view_of(kind, dtype):
    """(parameter view, the tensor that owns its memory)"""
    if kind == "channels_last":
        base = torch.randn(6, 10, 9, 7, dtype=torch.float64).to(dtype).to(memory_format=torch.channels_last)
        return base, base
    if kind == "transposed":
        base = torch.randn(70, 90, dtype=torch.float64).to(dtype)
        return base.t(), base
    if kind == "strided":
        base = torch.randn(80, 90, dtype=torch.float64).to(dtype)
        return base[::2, ::2], base
    shape = {"plain": (513, 129), "scalar": (), "empty": (0,), "ones": (1, 40, 1)}[kind]
    base = torch.randn(shape, dtype=torch.float64).to(dtype)
    return base, base


# gradient layouts: "same" follows the parameter, "contiguous" never does, "flips" changes mid-run
def gradient(param, values, mode, step):
    if mode == "contiguous" or (mode == "flips" and step % 3 == 2):
        return values.contiguous()
    grad = torch.empty_like(param, memory_format=torch.preserve_format)
    return grad.copy_(values)


def trajectory(cls, kw, kinds, grad_mode, how, dtype=torch.float32, steps=7):
    torch.manual_seed(0)
    pairs = [view_of(kind, dtype) for kind in kinds]
    params = [view.detach().requires_grad_() for view, _ in pairs]
    untouched = []
    for (view, base), kind in zip(pairs, kinds):
        if kind == "strided":
            mask = torch.ones_like(base, dtype=torch.bool)
            mask[::2, ::2] = False
            untouched.append((base, mask, base.clone()))
    opt = cls(params, **kw, **({"fused": True} if how == "own-fused" else {}))
    if how in ("fuse_optimizer", "own-fused"):
        fuse_optimizer(opt)
    gen = torch.Generator().manual_seed(7)
    for step in range(steps):
        for i, p in enumerate(params):
            values = torch.randn(p.shape, generator=gen, dtype=torch.float64).to(dtype)
            p.grad = None if (i == 1 and step % 2) else gradient(p, values, grad_mode, step)
        opt.step()
    outside = sum(int((base.detach()[mask] != old[mask]).sum()) for base, mask, old in untouched)
    return [p.detach().contiguous().clone() for p in params], outside, opt


def main():
    print("1. every optimizer, parameter layout and gradient layout")
    layouts = {"plain+scalar+empty+ones": ["plain", "scalar", "empty", "ones"],
               "channels_last": ["channels_last", "plain"], "transposed": ["transposed", "plain"],
               "strided": ["strided", "plain"]}
    for name, (cls, kw) in OPTS.items():
        worst, bad, ran_fused = 0.0, [], {}
        for layout, kinds in layouts.items():
            for grad_mode in ("same", "contiguous", "flips"):
                truth, _, _ = trajectory(cls, kw, kinds, grad_mode, "default", torch.float64)
                plain, _, _ = trajectory(cls, kw, kinds, grad_mode, "default")
                allowed = max(3 * distance(plain, truth), 3e-6)
                for how in ("fuse_optimizer", "own-fused"):
                    got, outside, opt = trajectory(cls, kw, kinds, grad_mode, how)
                    err = distance(got, truth)
                    worst = max(worst, err)
                    if err > allowed or outside:
                        bad.append(f"{layout}/{grad_mode}/{how}: {err:.1e}, outside {outside}")
                    if how == "fuse_optimizer":
                        ran_fused[(layout, grad_mode)] = fused_stats(opt)["fused"]
        check(f"{name}: matches the float64 reference everywhere", not bad, bad[0] if bad else f"worst {worst:.1e}")
        used = (ran_fused[("plain+scalar+empty+ones", "same")] == 7 and ran_fused[("channels_last", "same")] == 7
                and ran_fused[("transposed", "same")] == 7 and ran_fused[("strided", "same")] == 0
                and ran_fused[("channels_last", "contiguous")] == 0 and 0 < ran_fused[("channels_last", "flips")] < 7)
        check(f"{name}: really fused where safe, and only there", used, str(sorted(ran_fused.values())))

    print("2. double precision stays double")
    for name in ("sgd-momentum", "adamw"):
        cls, kw = OPTS[name]
        a, _, _ = trajectory(cls, kw, ["plain"], "same", "default", torch.float64)
        b, _, _ = trajectory(cls, kw, ["plain"], "same", "fuse_optimizer", torch.float64)
        check(f"{name} float64", distance(b, a) < 1e-12, f"{distance(b, a):.1e}")

    print("3. resume a channels_last checkpoint into a contiguous model (issue 205497)")

    def conv():
        torch.manual_seed(0)
        return nn.Conv2d(3, 8, 3)

    def one_step(model, opt, seed, dtype=torch.float32):
        torch.manual_seed(seed)
        opt.zero_grad(set_to_none=True)
        model(torch.randn(4, 3, 8, 8).to(dtype)).square().mean().backward()
        opt.step()

    for cls in (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD, torch.optim.Adagrad):
        kw = dict(lr=0.01, momentum=0.9) if cls is torch.optim.SGD else dict(lr=0.01)
        source = conv().to(memory_format=torch.channels_last)
        source_opt = cls(source.parameters(), **kw)
        for i in range(3):
            one_step(source, source_opt, i)
        blob = io.BytesIO()
        torch.save({"m": source.state_dict(), "o": source_opt.state_dict()}, blob)
        results = {}
        for how in ("default", "fused=True", "fuse_optimizer"):
            blob.seek(0)
            saved = torch.load(blob, weights_only=True)
            model = conv()
            model.load_state_dict(saved["m"])
            opt = cls(model.parameters(), **kw, **({"fused": True} if how == "fused=True" else {}))
            opt.load_state_dict(saved["o"])
            if how == "fused=True":
                for group in opt.param_groups:      # load_state_dict() took the saved flag
                    group["fused"], group["foreach"] = True, False
            if how == "fuse_optimizer":
                fuse_optimizer(opt)
            one_step(model, opt, 99)
            results[how] = [p.detach().clone() for p in model.parameters()]
        raw = distance(results["fused=True"], results["default"])
        ours = distance(results["fuse_optimizer"], results["default"])
        check(f"{cls.__name__}: fuse_optimizer is right after the resume", ours < 1e-6,
              f"ours {ours:.1e}, plain fused=True {raw:.1e}")

    print("4. flags, checkpoints, copies, closures, refusals")
    p = torch.randn(300, 200, requires_grad=True)
    opt = fuse_optimizer(torch.optim.AdamW([p], lr=0.01))
    fuse_optimizer(opt)                              # twice is once
    p.grad = torch.randn_like(p)
    opt.step()
    group = opt.state_dict()["param_groups"][0]
    check("state_dict() carries the original flags", group.get("fused") is None and group.get("foreach") is None,
          f"fused={group.get('fused')} foreach={group.get('foreach')}")
    check("one hook pair even if called twice", fused_stats(opt)["fused"] == 1)
    opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    p.grad = torch.randn_like(p)
    opt.step()
    check("still fused after load_state_dict()", fused_stats(opt)["fused"] == 2)
    twin = copy.deepcopy(opt)
    check("a deep copy is a plain optimizer with plain flags",
          not twin.param_groups[0].get("fused") and twin not in h618_torch.optim._installed)
    unfuse_optimizer(opt)
    p.grad = torch.randn_like(p)
    opt.step()
    check("unfuse_optimizer() removes it", opt not in h618_torch.optim._installed
          and not opt.param_groups[0].get("fused"))

    def closure_run(fused):
        torch.manual_seed(0)
        layer = nn.Linear(40, 40).to(torch.float32)
        o = torch.optim.SGD(layer.parameters(), lr=0.1, momentum=0.9)
        if fused:
            fuse_optimizer(o)
        x = torch.randn(8, 40)

        def closure():
            o.zero_grad()
            loss = layer(x).square().mean()
            loss.backward()
            return loss
        losses = [o.step(closure).item() for _ in range(3)]
        return losses, o
    want, _ = closure_run(False)
    got, o = closure_run(True)
    check("step(closure) takes the ordinary path and returns the loss",
          got == want and fused_stats(o)["fused"] == 0, str(fused_stats(o)["last_reason"]))

    p = torch.randn(50, 50, requires_grad=True)
    own = fuse_optimizer(torch.optim.Adam([p], lr=0.01, fused=True))
    p.grad = torch.randn(50, 50).t()
    own.step()
    check("a caller's own fused=True is switched off for the unsafe step and then restored",
          fused_stats(own)["unfused"] == 1 and own.param_groups[0]["fused"] is True)

    emb = nn.Embedding(100, 8, sparse=True)
    o = fuse_optimizer(torch.optim.SGD(emb.parameters(), lr=0.1))
    before = emb.weight.detach().clone()
    emb(torch.tensor([1, 2, 3])).sum().backward()
    o.step()
    moved = (emb.weight.detach() != before).any(dim=1).nonzero().flatten().tolist()
    check("sparse gradients work", moved == [1, 2, 3], str(moved))

    half = torch.randn(10, 10, dtype=torch.bfloat16, requires_grad=True)
    o = fuse_optimizer(torch.optim.SGD([half], lr=0.1))
    half.grad = torch.ones_like(half)
    o.step()
    check("bfloat16 parameters take the ordinary path", fused_stats(o)["fused"] == 0)

    try:
        fuse_optimizer(torch.optim.RMSprop([p]))
        check("an unsupported optimizer is refused", False)
    except TypeError:
        check("an unsupported optimizer is refused", True)

    def broken(fused):
        a = torch.randn(20, requires_grad=True)
        o = fuse_optimizer(torch.optim.SGD([a], lr=0.1)) if fused else torch.optim.SGD([a], lr=0.1)
        return a, o
    a, o = broken(True)
    h618_torch.optim._before_step(o, (), {})         # as if step() had raised after the check
    a.grad = None
    o.step()
    check("flags are restored after a step that failed", not o.param_groups[0].get("fused"))

    print("5. a real convolution model, trained in both layouts, with a scheduler")
    for fmt in (torch.contiguous_format, torch.channels_last):
        for cls in (torch.optim.SGD, torch.optim.AdamW):
            kw = dict(lr=0.003, momentum=0.9) if cls is torch.optim.SGD else dict(lr=0.001)

            def train(fused, dtype=torch.float32):
                torch.manual_seed(0)
                model = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                                      nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.Conv2d(16, 32, 1),
                                      nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))
                model = model.to(dtype).to(memory_format=fmt)
                x = torch.randn(16, 3, 24, 24).to(dtype).contiguous(memory_format=fmt)
                y = torch.arange(16) % 10
                o = cls(model.parameters(), **kw)
                if fused:
                    fuse_optimizer(o)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(o, 8)
                losses = []
                for _ in range(8):
                    o.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(model(x), y)
                    loss.backward()
                    o.step()
                    sched.step()
                    losses.append(loss.item())
                weights = torch.cat([p.detach().contiguous().flatten().double() for p in model.parameters()])
                return losses, o, weights
            truth, _, true_weights = train(False, torch.float64)
            plain, _, plain_weights = train(False)
            ours, o, our_weights = train(True)
            # root-mean-square distance from the float64 weights: one unlucky element cannot decide it
            w_plain = (plain_weights - true_weights).pow(2).mean().sqrt().item()
            w_ours = (our_weights - true_weights).pow(2).mean().sqrt().item()
            check(f"{cls.__name__} {str(fmt).split('.')[-1]}: weights as close to float64 as the ordinary ones",
                  w_ours <= max(3 * w_plain, 1e-7),
                  f"rms ordinary {w_plain:.1e}, fused {w_ours:.1e}, worst element ordinary "
                  f"{(plain_weights - true_weights).abs().max().item():.1e}, fused "
                  f"{(our_weights - true_weights).abs().max().item():.1e}")
            d_plain = max(abs(a - b) for a, b in zip(plain, truth))
            d_ours = max(abs(a - b) for a, b in zip(ours, truth))
            stats = fused_stats(o)
            check(f"{cls.__name__} {str(fmt).split('.')[-1]}: loss curve as close to float64 as the ordinary one",
                  d_ours <= max(4 * d_plain, 2e-4) and stats["fused"] == 8 and stats["unfused"] == 0,
                  f"ordinary {d_plain:.1e}, fused {d_ours:.1e}, fused steps {stats['fused']}")

    print(f"{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
