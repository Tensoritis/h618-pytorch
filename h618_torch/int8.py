"""INT8 inference for nn.Linear on the kernel library.

    model.eval()
    h618_torch.quantize_int8(model)          # in place; the float32 weights are released
    with torch.no_grad():
        y = model(x)

The weight is quantized once, with one scale per output; each input row is quantized when it
arrives, with its own scale. Sums are exact integers, so the error is the two roundings. This
**changes the model's outputs** (about 0.5% relative error per layer on random data, which
says nothing about your model's accuracy: check it on your own data).

It is built for batches of one or a few rows, where reading the weight from DRAM is the limit.
For large batches the float32 kernels are usually faster, so measure your batch size.
Inference only.
"""
import torch

from . import _lib

__all__ = ["Int8Linear", "quantize_int8"]

# modules that read their children's .weight directly instead of calling them
_SKIP_TYPES = (torch.nn.MultiheadAttention, torch.nn.TransformerEncoderLayer,
               torch.nn.TransformerDecoderLayer)


class Int8Linear(torch.nn.Module):
    """A frozen nn.Linear with an int8 weight. Build one with `Int8Linear(linear)`.

    Its buffers (packed_weight, weight_scale, bias) go into state_dict(), so a quantized
    model can be saved and loaded into another quantized model of the same shape.
    """

    def __init__(self, linear):
        super().__init__()
        w = linear.weight
        if w.device.type != "cpu" or not w.is_floating_point():
            raise TypeError("Int8Linear needs a floating-point CPU weight")
        w = w.detach().to(torch.float32).contiguous()
        self.out_features, self.in_features = w.shape
        ctx = _lib.default_ctx()
        size = ctx.i8_size(self.out_features, self.in_features)
        if size <= 0:
            raise ValueError(f"unsupported shape for int8: {tuple(w.shape)}")
        packed = torch.empty(size, dtype=torch.int8)
        scales = torch.empty((self.out_features + 7) // 8 * 8, dtype=torch.float32)
        ctx.i8_pack(self.out_features, self.in_features, w.data_ptr(), w.stride(0), True,
                    packed.data_ptr(), scales.data_ptr())
        self.register_buffer("packed_weight", packed)
        self.register_buffer("weight_scale", scales)
        bias = linear.bias
        self.register_buffer("bias", None if bias is None
                             else bias.detach().to(torch.float32).contiguous().clone())
        self.train(linear.training)

    def forward(self, x):
        if torch.is_grad_enabled() and x.requires_grad:
            raise RuntimeError("Int8Linear is inference only: call it under torch.no_grad()")
        if x.device.type != "cpu" or not x.is_floating_point():
            raise TypeError("Int8Linear needs a floating-point CPU input")
        if x.dim() < 1 or x.shape[-1] != self.in_features:
            raise RuntimeError(f"Int8Linear expects {self.in_features} input features, "
                               f"got shape {tuple(x.shape)}")
        if (self.packed_weight.dtype != torch.int8
                or self.weight_scale.dtype != torch.float32
                or (self.bias is not None and self.bias.dtype != torch.float32)):
            raise TypeError("Int8Linear buffers changed dtype (was .half() or .double() "
                            "applied to the model?)")
        a = x.detach().to(torch.float32).reshape(-1, self.in_features).contiguous()
        M = a.shape[0]
        out = torch.empty(M, self.out_features, dtype=torch.float32)
        if M:
            bias = self.bias
            _lib.default_ctx().i8_gemm(
                M, self.out_features, self.in_features, a.data_ptr(), self.in_features,
                self.packed_weight.data_ptr(), self.weight_scale.data_ptr(),
                out.data_ptr(), self.out_features,
                0 if bias is None else bias.data_ptr())
        return out.reshape(*x.shape[:-1], self.out_features).to(x.dtype)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}")


def quantize_int8(model, min_weights=65536, skip=()):
    """Replace the nn.Linear modules of `model` with Int8Linear, in place; returns the model.

    min_weights: smaller layers stay float32 (they fit in cache, so int8 gains little).
    skip: names, as in model.named_modules(), to leave alone - for example an output head
    that is sensitive to quantization. A module listed twice in the model stays shared.
    Linear layers inside nn.MultiheadAttention and nn.Transformer*Layer are left alone,
    because those modules read the weights directly. Only exact nn.Linear and FastLinear
    modules are replaced; other subclasses may do more than a plain linear map.
    If the model itself is a Linear, use the return value.
    """
    if not _lib.available():
        raise RuntimeError(f"the kernel library is not available: {_lib.error()}")
    from .mode import FastLinear
    skip = set(skip)
    made = {}

    def eligible(m):
        return (type(m) in (torch.nn.Linear, FastLinear)
                and not getattr(m, "fused_relu", False)
                and m.weight.numel() >= min_weights
                and not m._forward_hooks and not m._forward_pre_hooks)

    def replace(m):
        if id(m) not in made:
            made[id(m)] = Int8Linear(m)
        return made[id(m)]

    def visit(module, prefix):
        if isinstance(module, _SKIP_TYPES):
            return
        for name, child in list(module._modules.items()):
            full = prefix + name
            if child is None or full in skip:
                continue
            if eligible(child):
                module._modules[name] = replace(child)
            else:
                visit(child, full + ".")

    if eligible(model):
        return replace(model)
    visit(model, "")
    return model
