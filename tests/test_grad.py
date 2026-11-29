#!/usr/bin/env python3
"""Training under fast_mode() must give the same gradients as stock torch.

    python tests/test_grad.py

Every case runs once in stock torch and once through the library with the size threshold at
zero, then compares the output and every gradient. A kernel writes its result through a raw
pointer, which autograd cannot see, so any op that reaches one while gradients are needed
either raises or, worse, silently drops part of a gradient. Each case therefore also uses
its inputs a second time outside the op: a dropped term then shows up as a wrong number
instead of an error.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import ops  # noqa: E402

_fail = 0
_checks = 0


def check(name, cond, detail=""):
    global _fail, _checks
    _checks += 1
    if cond:
        print(f"  ok   {name}" + (f"  ({detail})" if detail else ""))
    else:
        _fail += 1
        print(f"  FAIL {name}" + (f"  ({detail})" if detail else ""))


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def run(fn, inputs, needs):
    leaves = [t.clone().requires_grad_(n) for t, n in zip(inputs, needs)]
    y = fn(*leaves)
    loss = (y * y).sum()
    for t in leaves:                      # a second use of every input: see the docstring
        if t.requires_grad:
            loss = loss + t.sum()
    loss.backward()
    return y.detach().clone(), [t.grad for t in leaves if t.requires_grad]


def case(name, fn, shapes, needs=None, ref=None):
    torch.manual_seed(0)
    inputs = [torch.randn(*s) * 0.1 for s in shapes]
    needs = needs or [True] * len(inputs)
    want_y, want_g = run(ref or fn, inputs, needs)   # ref: stock torch when fn is the library
    try:
        ops.MIN_MACS = ops.LINEAR_MIN_MACS = 0
        with h618_torch.fast_mode(precision="f32"):
            got_y, got_g = run(fn, inputs, needs)
    except Exception as e:  # noqa: BLE001
        check(name, False, f"{type(e).__name__}: {str(e)[:150]}")
        return
    errs = [rel(got_y, want_y)] + [float("inf") if g is None else rel(g, w)
                                   for g, w in zip(got_g, want_g)]
    check(name, max(errs) < 1e-4, "output, grads: " + " ".join(f"{e:.1e}" for e in errs))


def main():
    print("matmul family, both operands trainable")
    case("a @ b, 2-D", lambda a, b: a @ b, [(48, 64), (64, 32)])
    case("torch.mm", torch.mm, [(48, 64), (64, 32)])
    case("matmul, 3-D @ 2-D", torch.matmul, [(2, 24, 64), (64, 32)])
    case("matmul, batched", torch.matmul, [(2, 24, 64), (2, 64, 32)])
    case("bmm", torch.bmm, [(3, 24, 64), (3, 64, 32)])
    case("addmm", torch.addmm, [(48, 32), (48, 64), (64, 32)])
    case("baddbmm", torch.baddbmm, [(3, 24, 32), (3, 24, 64), (3, 64, 32)])
    case("vector @ matrix", torch.matmul, [(64,), (64, 32)])
    case("matrix @ vector", torch.matmul, [(48, 64), (64,)])

    print("only one operand trainable")
    case("a @ b, a trains", lambda a, b: a @ b, [(48, 64), (64, 32)], [True, False])
    case("a @ b, b trains", lambda a, b: a @ b, [(48, 64), (64, 32)], [False, True])

    print("linear and activations (custom autograd ops)")
    case("F.linear + bias", F.linear, [(48, 64), (32, 64), (32,)])
    case("F.linear, 3-D input", F.linear, [(2, 24, 64), (32, 64), (32,)])
    case("F.linear then silu", lambda x, w: F.silu(F.linear(x, w)), [(48, 64), (32, 64)])
    case("F.linear then tanh gelu", lambda x, w: F.gelu(F.linear(x, w), approximate="tanh"),
         [(48, 64), (32, 64)])
    case("LoRA-style x @ A @ B", lambda x, a, b: x @ a @ b, [(48, 64), (64, 8), (8, 32)],
         [False, True, True])

    print("direct calls into ops")
    case("ops.gemm", lambda a, b: ops.gemm(a, b, force=True), [(48, 64), (64, 32)],
         ref=torch.mm)
    case("ops.matmul", ops.matmul, [(48, 64), (64, 32)], ref=torch.matmul)
    case("ops.bmm", ops.bmm, [(3, 24, 64), (3, 64, 32)], ref=torch.bmm)

    print("Linear training, both backward implementations")
    prev = ops.BACKWARD
    for who in ("torch", "kernels"):
        ops.BACKWARD = who
        case(f"backward on {who}: F.linear + bias", F.linear, [(48, 64), (32, 64), (32,)])
        case(f"backward on {who}: 3-D input", F.linear, [(2, 24, 64), (32, 64), (32,)])
        case(f"backward on {who}: two layers",
             lambda x, w, v: F.linear(torch.relu(F.linear(x, w)), v),
             [(48, 64), (96, 64), (32, 96)], [False, True, True])
    ops.BACKWARD = prev

    print("the forward pass of Linear training still runs on the kernels")
    x, w = torch.randn(48, 64), torch.randn(32, 64, requires_grad=True)
    ops.MIN_MACS = ops.LINEAR_MIN_MACS = 0
    before = ops.stats()["gemm_calls"]
    with h618_torch.fast_mode(precision="f32"):
        F.linear(x, w)
    used = ops.stats()["gemm_calls"] - before
    check("one kernel call for one training forward", used == 1, f"{used}")

    print(f"\n{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
