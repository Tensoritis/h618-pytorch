#!/usr/bin/env python3
"""Checks for Int8Linear and quantize_int8.

    python tests/test_int8.py

The exact integer arithmetic is checked against a reference by the C tests; this covers the
PyTorch side: shapes, accuracy against float32, which modules get replaced, and misuse.
Everything runs on any machine (no board needed).
"""
import copy
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import h618_torch  # noqa: E402
from h618_torch import Int8Linear, quantize_int8  # noqa: E402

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
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def raises(fn, kind):
    try:
        fn()
    except kind:
        return True
    return False


def main():
    torch.manual_seed(0)
    print("against float32")
    for k, n, shape, bias in [(256, 256, (1,), True), (300, 301, (5,), False),
                              (1024, 77, (2, 3), True), (13, 5, (4,), True),
                              (512, 512, (), True), (2048, 1000, (40,), True)]:
        lin = nn.Linear(k, n, bias=bias).eval()
        x = torch.randn(*shape, k)
        with torch.no_grad():
            want = lin(x)
            got = Int8Linear(lin)(x)
        err = rel(got, want)
        check(f"Linear {k}->{n} input {tuple(x.shape)}",
              got.shape == want.shape and got.dtype == want.dtype and err < 0.03,
              f"rel err {err:.1e}")

    lin = nn.Linear(256, 128).eval()
    q = Int8Linear(lin)
    with torch.no_grad():
        x = torch.randn(6, 512)
        check("a strided input is read correctly",
              torch.equal(q(x[:, ::2]), q(x[:, ::2].contiguous())))
        check("zeros give the bias", torch.allclose(q(torch.zeros(2, 256)),
                                                    lin.bias.expand(2, -1)))
        two = torch.randn(2, 256)
        check("rows are quantized independently",
              torch.equal(q(torch.stack([two[0], two[1] * 1000]))[0], q(two[:1])[0]))
        bad = two.clone()
        bad[1, 7] = float("inf")
        out = q(bad)
        check("a non-finite row gives NaN and only that row",
              bool(out[1].isnan().all()) and bool(out[0].isfinite().all()))
        check("an empty batch works", q(torch.zeros(0, 256)).shape == (0, 128))
        check("bfloat16 input keeps its dtype", q(two.to(torch.bfloat16)).dtype == torch.bfloat16)

    print("misuse")
    with torch.no_grad():
        check("wrong feature count is refused", raises(lambda: q(torch.zeros(2, 255)),
                                                       RuntimeError))
        half = copy.deepcopy(q).half()
        check(".half() on the module is refused", raises(lambda: half(torch.zeros(1, 256)),
                                                         TypeError))
    check("autograd is refused",
          raises(lambda: q(torch.zeros(1, 256, requires_grad=True)), RuntimeError))
    broken = nn.Linear(64, 64)
    with torch.no_grad():
        broken.weight[3, 3] = float("nan")
    check("a NaN weight is refused", raises(lambda: Int8Linear(broken), RuntimeError))

    print("quantize_int8")
    shared = nn.Linear(256, 256)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.big = nn.Linear(256, 512)
            self.small = nn.Linear(512, 16)
            self.back = nn.Linear(16, 256)
            self.s1, self.s2 = shared, shared
            self.keep = nn.Linear(256, 256)
            self.layer = nn.TransformerEncoderLayer(256, 4, 512, batch_first=True)

        def forward(self, x):
            x = self.back(self.small(torch.relu(self.big(x))))
            return self.layer(self.keep(self.s2(self.s1(x))))

    model = Net().eval()
    x = torch.randn(1, 6, 256)
    with torch.no_grad():
        want = model(x)
    got_model = quantize_int8(model, min_weights=65536, skip=("keep",))
    check("returns the same object", got_model is model)
    check("large layers are replaced", isinstance(model.big, Int8Linear))
    check("small layers stay", type(model.small) is nn.Linear and type(model.back) is nn.Linear)
    check("skip is honoured", type(model.keep) is nn.Linear)
    check("a shared layer stays shared", model.s1 is model.s2
          and isinstance(model.s1, Int8Linear))
    check("TransformerEncoderLayer is left alone", type(model.layer.linear1) is nn.Linear)
    with torch.no_grad():
        got = model(x)
    check("the model still agrees", rel(got, want) < 0.1, f"rel err {rel(got, want):.1e}")
    with torch.no_grad(), h618_torch.fast_mode():
        inside = model(x)
    check("works inside fast_mode", rel(inside, got) < 1e-3, f"rel diff {rel(inside, got):.1e}")

    print("state_dict")
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    other = quantize_int8(Net().eval(), skip=("keep",))
    other.load_state_dict(torch.load(buf, weights_only=True))
    with torch.no_grad():
        check("a saved quantized model loads and matches", torch.equal(other(x), got))
    float_bytes = 256 * 512 * 4
    check("the packed weight is a quarter of float32",
          model.big.packed_weight.numel() == float_bytes // 4,
          f"{model.big.packed_weight.numel()} bytes vs {float_bytes}")

    top = quantize_int8(nn.Linear(512, 512).eval())
    check("a bare Linear is returned replaced", isinstance(top, Int8Linear))

    print(f"\n{_checks - _fail}/{_checks} checks passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:                               # noqa: BLE001 - a crash is a failed check
        import traceback
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
