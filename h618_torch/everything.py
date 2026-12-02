"""One call for every H618 optimization that works by replacing a module's forward:

    import h618_torch
    h618_torch.everything.patch(model)          # NEON kernels + autotuned conv/linear dispatch
    opt = h618_torch.elem.AdamW(model.parameters(), lr=1e-3)

Order matters and is handled here: BN+ReLU / pooling / GELU kernels, the elementwise batches, then the autotuned
Conv/ConvTranspose/Linear dispatch last. The first forward pass of each new layer shape takes a little longer (timing
both implementations once). `unpatch(model)` restores everything."""
from . import autolayer, elem, elem2, elem3, nnops, trainops


def patch(model, autotune=True):
    n = nnops.patch(model) + trainops.patch(model) + elem.patch(model) + elem2.patch(model) + elem3.patch(model)
    if autotune:
        n += autolayer.patch(model)
    return n


def unpatch(model):
    autolayer.unpatch(model); elem3.unpatch(model); elem2.unpatch(model); elem.unpatch(model); trainops.unpatch(model); nnops.unpatch(model)
