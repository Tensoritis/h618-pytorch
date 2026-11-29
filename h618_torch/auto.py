"""optimize(): try the ways of running a model, check each one's output, keep the fastest.

    from h618_torch import optimize

    fast = optimize(model.eval(), [(x1,), (x2,)])   # a few real inputs
    print(fast.report())
    y = fast(x)

No single setting is the best on this chip for every model. Switching oneDNN off makes some
Linear-heavy models several times faster and makes some convolution models slower; a traced
graph with oneDNN fusion halves one CNN's time and multiplies a transformer's by 2.5
(results/sweep-*.txt). So nothing is assumed: every candidate is built for *your* model, run
on *your* inputs, compared with plain PyTorch, and timed.

Candidates (float32 unless int8=True):

    stock            plain eager PyTorch, always the reference
    onednn-off       torch.backends.mkldnn.enabled = False while the model runs
    onednn-conv-only oneDNN off, but on again inside every convolution module
    channels-last    a copy of the model in NHWC layout (convolution models)
    jit-freeze       traced, frozen, torch.jit.optimize_for_inference
    jit-onednn       traced and frozen with oneDNN Graph fusion
    kernels          h618_torch.fast_mode(), when the kernel library is built (with fp16
                     weight storage if the process was started with H618_OPTS=wf16=1)
    int8-dynamic     (int8=True) torch dynamic INT8 for Linear / LSTM
    int8-static      (int8=True) FX static INT8 for convolution models, qnnpack

and sensible combinations of these. What protects you from a wrong answer:

* a candidate is kept only if every output matches stock within `tolerance` on every input
  you gave, plus one made-up variant when you give only one;
* a traced graph freezes the Python control flow and often the shapes it saw, so it only
  serves input shapes that were verified; any other shape goes to the best untraced
  candidate. A branch that depends on tensor *values* can still slip through if none of the
  inputs takes it: pass trace=False for such a model;
* global PyTorch switches are set only while the model runs and are put back afterwards;
* your model is not modified. Candidates that need a changed model work on a copy.

This is for inference with fixed weights: a traced, channels-last or INT8 copy does not see
later changes to the original. The switches are process-wide, so do not call the result from
several threads at once.
"""
import contextlib
import copy
import gc
import os
import statistics
import time
import warnings

import torch
from torch import nn

__all__ = ["optimize", "Optimized"]

# Read by PyTorch when it first runs a matmul, so it only works when set before the program
# starts: a value no layer reaches keeps Linear on BLAS while convolutions keep oneDNN.
_ENV_HINT = "TORCH_MKLDNN_MATMUL_MIN_DIM=1000000000"


# ------------------------------------------------------------------------------ switches --
@contextlib.contextmanager
def _switches(onednn=None, jit_fusion=None, engine=None):
    """Set process-wide switches for the duration of a call, then restore them."""
    undo = []
    try:
        if onednn is not None:
            old = torch.backends.mkldnn.enabled
            torch.backends.mkldnn.enabled = onednn
            undo.append(lambda old=old: setattr(torch.backends.mkldnn, "enabled", old))
        if jit_fusion is not None:
            old_fusion = torch.jit.onednn_fusion_enabled()
            torch.jit.enable_onednn_fusion(jit_fusion)
            undo.append(lambda old=old_fusion: torch.jit.enable_onednn_fusion(old))
        if engine is not None:
            old_engine = torch.backends.quantized.engine
            torch.backends.quantized.engine = engine
            undo.append(lambda old=old_engine: setattr(torch.backends.quantized, "engine", old))
        yield
    finally:
        for fn in reversed(undo):
            fn()


@contextlib.contextmanager
def _onednn_inside_convolutions(module):
    """With oneDNN switched off, switch it on again while each convolution module runs.

    The hooks exist only inside this block. Flipping the switch costs about 5 us here.
    """
    def enter(_module, _inputs):
        torch.backends.mkldnn.enabled = True

    def leave(_module, _inputs, _output):
        torch.backends.mkldnn.enabled = False

    handles = []
    try:
        for m in module.modules():
            if isinstance(m, nn.modules.conv._ConvNd):
                handles.append(m.register_forward_pre_hook(enter))
                handles.append(m.register_forward_hook(leave, always_call=True))
        yield
    finally:
        for h in handles:
            h.remove()


# -------------------------------------------------------------------- inputs and outputs --
def _examples(example_inputs):
    """Normalise to a list of (args, kwargs)."""
    def one(e):
        if isinstance(e, dict):
            return (), dict(e)
        if isinstance(e, tuple):
            return e, {}
        return (e,), {}
    if isinstance(example_inputs, list):
        if not example_inputs:
            raise ValueError("example_inputs is an empty list")
        return [one(e) for e in example_inputs]
    return [one(example_inputs)]


def _leaves(obj, out):
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for key in obj:
            _leaves(obj[key], out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _leaves(item, out)
    elif hasattr(obj, "__dataclass_fields__"):
        for key in obj.__dataclass_fields__:
            _leaves(getattr(obj, key), out)
    elif obj is not None and not isinstance(obj, (int, float, str, bool)):
        raise TypeError(f"cannot compare an output of type {type(obj).__name__}")
    else:
        out.append(obj)
    return out


def _snapshot(output):
    """The output's leaves, detached and copied so that later calls cannot change them."""
    snap = []
    for leaf in _leaves(output, []):
        if isinstance(leaf, torch.Tensor):
            leaf = leaf.dequantize() if leaf.is_quantized else leaf
            leaf = leaf.detach().clone(memory_format=torch.contiguous_format)
        snap.append(leaf)
    return snap


def _difference(got, want):
    """Largest relative error over all output tensors; inf for any structural mismatch."""
    if len(got) != len(want):
        return float("inf")
    worst = 0.0
    for g, w in zip(got, want):
        if not isinstance(w, torch.Tensor):
            if type(g) is not type(w) or g != w:
                return float("inf")
            continue
        if not isinstance(g, torch.Tensor) or g.shape != w.shape or g.dtype != w.dtype:
            return float("inf")
        if not w.is_floating_point():
            if not torch.equal(g, w):
                return float("inf")
            continue
        g, w = g.double(), w.double()
        finite = torch.isfinite(w)
        if not torch.equal(torch.isfinite(g), finite):
            return float("inf")
        if not torch.equal(torch.nan_to_num(g[~finite]), torch.nan_to_num(w[~finite])):
            return float("inf")
        if finite.any():
            err = (g[finite] - w[finite]).norm().item()
            worst = max(worst, err / max(w[finite].norm().item(), 1e-12))
    return worst


def _signature(args, kwargs):
    def sig(v):
        if isinstance(v, torch.Tensor):
            return ("tensor", tuple(v.shape), str(v.dtype))
        if isinstance(v, (list, tuple)):
            return ("seq",) + tuple(sig(i) for i in v)
        if isinstance(v, dict):
            return ("dict",) + tuple((k, sig(v[k])) for k in sorted(v))
        return ("value", repr(v))
    return sig(args), sig(kwargs)


def _variant(args, kwargs):
    """Same shapes, different values: floats re-drawn, integers and bools shuffled."""
    gen = torch.Generator().manual_seed(1234)

    def vary(v):
        if isinstance(v, torch.Tensor) and v.numel():
            if v.is_floating_point():
                std = v.float().std().item() if v.numel() > 1 else 1.0
                noise = torch.randn(v.shape, generator=gen)
                return (noise * (std or 1.0) + v.float().mean().item()).to(v.dtype)
            flat = v.reshape(-1)
            return flat[torch.randperm(flat.numel(), generator=gen)].reshape(v.shape)
        return v
    return tuple(vary(a) for a in args), {k: vary(v) for k, v in kwargs.items()}


def _to_channels_last(args):
    return tuple(a.contiguous(memory_format=torch.channels_last)
                 if isinstance(a, torch.Tensor) and a.dim() == 4 and a.is_floating_point()
                 else a for a in args)


# ---------------------------------------------------------------------------- candidates --
class _Candidate:
    def __init__(self, name, switches=None, channels_last=False, jit=None, kernels=False,
                 int8=None, conv_only=False):
        self.name = name
        self.switches = switches or {}
        self.channels_last = channels_last
        self.jit = jit                  # None, "freeze" or "fusion"
        self.kernels = kernels
        self.thresholds = None          # the kernel dispatcher's, measured under `switches`
        self.conv_only = conv_only      # oneDNN on inside convolution modules only
        self.int8 = int8                # None, ("dynamic", engine) or ("static", engine)

    @property
    def traced(self):
        return self.jit is not None

    def build(self, model, example, calibration):
        """The module this candidate runs (the original itself when nothing is changed)."""
        module = model
        if self.channels_last or self.int8:
            module = copy.deepcopy(model)
        if self.channels_last:
            module = module.to(memory_format=torch.channels_last)
        args = _to_channels_last(example[0]) if self.channels_last else example[0]
        if self.int8:
            module = self._quantize(module, args, calibration)
        if self.jit:
            if example[1]:
                raise RuntimeError("tracing needs positional inputs")
            with torch.no_grad():
                traced = torch.jit.trace(module, args, check_trace=False, strict=False)
                module = torch.jit.freeze(traced)
                if self.jit == "freeze":
                    module = torch.jit.optimize_for_inference(module)
        return module

    def _quantize(self, module, args, calibration):
        kind, engine = self.int8
        if kind == "dynamic":
            return torch.ao.quantization.quantize_dynamic(module, {nn.Linear, nn.LSTM},
                                                          dtype=torch.qint8)
        from torch.ao.quantization import get_default_qconfig_mapping
        from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
        prepared = prepare_fx(module, get_default_qconfig_mapping(engine), args)
        with torch.no_grad():
            for cal_args, cal_kwargs in calibration:
                if self.channels_last:
                    cal_args = _to_channels_last(cal_args)
                prepared(*cal_args, **cal_kwargs)
        return convert_fx(prepared)

    @contextlib.contextmanager
    def active(self, module=None):
        with _switches(**self.switches):
            if self.conv_only and module is not None:
                with _onednn_inside_convolutions(module):
                    yield
            elif self.kernels:
                with self._kernels():
                    yield
            else:
                yield

    @contextlib.contextmanager
    def _kernels(self):
        """fast_mode(), with the kernel-or-torch size thresholds that belong to this
        candidate: they come from timing torch, whose speed depends on the switches."""
        from . import mode, ops
        before = ops.MIN_MACS, ops.LINEAR_MIN_MACS
        try:
            if self.thresholds is None:
                if "H618_MIN_MACS" not in os.environ:
                    ops.MIN_MACS = ops.LINEAR_MIN_MACS = None
                    ops.calibrate()
                self.thresholds = ops.MIN_MACS, ops.LINEAR_MIN_MACS
            ops.MIN_MACS, ops.LINEAR_MIN_MACS = self.thresholds
            with mode.fast_mode():
                yield
        finally:
            ops.MIN_MACS, ops.LINEAR_MIN_MACS = before

    def run(self, module, args, kwargs):
        """Call `module` the way this candidate does; switches must already be active."""
        if self.channels_last:
            args = _to_channels_last(args)
        return module(*args, **kwargs)


def _candidates(model, examples, int8, kernels, trace):
    mods = list(model.modules())
    conv2d = any(isinstance(m, nn.Conv2d) for m in mods)
    conv = any(isinstance(m, nn.modules.conv._ConvNd) for m in mods)
    image = any(isinstance(a, torch.Tensor) and a.dim() == 4 and a.is_floating_point()
                for a in examples[0][0])
    positional = not any(kw for _a, kw in examples)
    off = {"onednn": False}
    out = [_Candidate("stock"), _Candidate("onednn-off", off)]
    if conv:
        out.append(_Candidate("onednn-conv-only", off, conv_only=True))
    layouts = [("", False)]
    if conv2d and image:
        layouts.append(("channels-last+", True))
        out += [_Candidate("channels-last", channels_last=True),
                _Candidate("channels-last+onednn-conv-only", off, channels_last=True,
                           conv_only=True)]
    if trace and positional:
        for prefix, cl in layouts:
            out += [
                _Candidate(prefix + "jit-freeze", {"jit_fusion": False}, cl, jit="freeze"),
                _Candidate(prefix + "jit-freeze+onednn-off", {"onednn": False,
                           "jit_fusion": False}, cl, jit="freeze"),
                _Candidate(prefix + "jit-onednn", {"jit_fusion": True}, cl, jit="fusion"),
            ]
    if kernels:
        from . import _lib
        if _lib.available():
            out += [_Candidate("kernels", kernels=True),
                    _Candidate("kernels+onednn-off", off, kernels=True)]
    if int8:
        engines = torch.backends.quantized.supported_engines
        if any(isinstance(m, (nn.Linear, nn.LSTM)) for m in mods):
            for engine in ("onednn", "qnnpack"):
                if engine in engines:
                    out.append(_Candidate(f"int8-dynamic-{engine}",
                                          {"engine": engine, "onednn": False},
                                          int8=("dynamic", engine)))
        # qnnpack only: static INT8 through onednn was 3x to 7x slower than float32 here
        if conv and positional and "qnnpack" in engines:
            for prefix, cl in layouts:
                out.append(_Candidate(prefix + "int8-static-qnnpack",
                                      {"engine": "qnnpack", "onednn": False}, cl,
                                      int8=("static", "qnnpack")))
    return out


# ------------------------------------------------------------------------------- measure --
def _verify(cand, module, examples, references):
    """Largest difference from stock over every input."""
    worst = 0.0
    with cand.active(module), torch.no_grad():
        for (args, kwargs), want in zip(examples, references):
            for _ in range(3 if cand.traced else 1):   # a traced graph is re-optimised while
                torch.manual_seed(0)                    # it warms up: check what it settles on
                got = _snapshot(cand.run(module, args, kwargs))
            worst = max(worst, _difference(got, want))
    return worst


def _time(cand, module, examples, seconds):
    """Median milliseconds per call, cycling through the inputs the user supplied."""
    def cycle():
        for args, kwargs in examples:
            cand.run(module, args, kwargs)
    with cand.active(module), torch.no_grad():
        cycle()
        cycle()
        times, spent = [], 0.0
        while len(times) < 3 or (spent < seconds and len(times) < 200):
            t0 = time.perf_counter()
            cycle()
            times.append(time.perf_counter() - t0)
            spent += times[-1]
    return statistics.median(times) * 1e3 / len(examples)


class Optimized:
    """What optimize() returns: call it like the model.

    .name       the setting that won
    .speedup    stock time / its time, as measured during the search
    .results    one dict per candidate: name, ms, diff, status
    """

    def __init__(self, chosen, module, fallback, fallback_module, shapes, results, speedup):
        self._chosen, self._module = chosen, module
        self._fallback, self._fallback_module = fallback, fallback_module
        self._shapes = shapes
        self.results = results
        self.name = chosen.name
        self.fallback_name = fallback.name
        self.speedup = speedup

    def __call__(self, *args, **kwargs):
        cand, module = self._chosen, self._module
        if cand.traced and _signature(args, kwargs) not in self._shapes:
            cand, module = self._fallback, self._fallback_module
        with cand.active(module), torch.no_grad():
            return cand.run(module, args, kwargs)

    def report(self):
        lines = [f"{'candidate':38s} {'ms':>10s} {'vs stock':>9s} {'diff':>9s}  status"]
        base = next(r["ms"] for r in self.results if r["name"] == "stock")
        for r in sorted(self.results, key=lambda r: (r["ms"] is None, r["ms"] or 0)):
            if r["ms"] is None:
                lines.append(f"{r['name']:38s} {'-':>10s} {'-':>9s} {'-':>9s}  {r['status']}")
            else:
                lines.append(f"{r['name']:38s} {r['ms']:10.2f} {base / r['ms']:8.2f}x "
                             f"{r['diff']:9.1e}  {r['status']}")
        lines.append(f"chosen: {self.name} ({self.speedup:.2f}x stock)")
        if self._chosen.traced:
            lines.append(f"input shapes that were not verified run as: {self.fallback_name}")
        if "onednn-off" in self.name and not self._chosen.kernels:
            lines.append("the same without this module: torch.backends.mkldnn.enabled = False")
        if "onednn-conv-only" in self.name:
            lines.append(f"close to it without this module: start Python with {_ENV_HINT} set")
        return "\n".join(lines)

    def __repr__(self):
        return f"<Optimized {self.name!r}, {self.speedup:.2f}x stock>"


def optimize(model, example_inputs, *, tolerance=1e-4, int8=False, int8_tolerance=0.05,
             calibration=None, kernels=True, trace=True, candidates=None, seconds=0.7,
             min_gain=1.03, verbose=False):
    """Return the fastest way found to run `model` for inference whose outputs match stock.

    model           an nn.Module in eval mode; it is not modified.
    example_inputs  a tensor, a tuple of positional arguments, a dict of keyword arguments,
                    or a *list* of any of those. Use real data, one entry for each input
                    shape you expect: speed is measured on these and outputs checked on them.
    tolerance       largest relative output difference accepted for float32 candidates.
    int8            also try INT8. It changes results by far more than float32 rounding, so
                    check the accuracy of the winner on your own validation data.
    int8_tolerance  largest relative output difference accepted for INT8 candidates.
    calibration     inputs for static INT8 calibration, in the same forms as example_inputs
                    (default: example_inputs, which is only good enough to compare speed).
    kernels         try h618_torch's kernel library too. Started with H618_OPTS=wf16=1 it
                    stores weights in fp16, which needs a tolerance of about 1e-3 to pass.
    trace           False skips the traced candidates (value-dependent control flow).
    candidates      names to restrict the search to, e.g. [previous.name] to skip searching.
    seconds         timing budget per candidate.
    min_gain        a candidate must beat stock by this factor to replace it.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("optimize() needs an nn.Module")
    if any(m.training for m in model.modules()):
        raise ValueError("call model.eval() first: optimize() is for inference")
    examples = _examples(example_inputs)
    calib = _examples(calibration) if calibration is not None else examples
    shapes = {_signature(a, k) for a, k in examples}
    checks = list(examples)
    if len(checks) == 1:
        checks.append(_variant(*checks[0]))

    stock = _Candidate("stock")
    references = []
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for i, (args, kwargs) in enumerate(checks):
            try:
                torch.manual_seed(0)
                first = _snapshot(model(*args, **kwargs))
                torch.manual_seed(0)
                again = _snapshot(model(*args, **kwargs))
            except Exception:
                if i >= len(examples):          # the made-up variant is not valid input
                    checks = checks[:i]
                    break
                raise
            if _difference(again, first) > tolerance:
                raise ValueError("the model gives different outputs for the same input "
                                 "(randomness or state in forward): nothing could be "
                                 "checked against it")
            references.append(first)

    todo = _candidates(model, examples, int8, kernels, trace)
    if candidates is not None:
        wanted = set(candidates)
        unknown = wanted - {c.name for c in todo}
        if unknown:
            raise ValueError(f"candidates not available for this model: {sorted(unknown)}")
        todo = [c for c in todo if c.name in wanted or c.name == "stock"]

    results, passed = [], []           # passed: (ms, candidate, module, result)
    with torch.random.fork_rng(devices=[]), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cand in todo:
            row = {"name": cand.name, "ms": None, "diff": None, "status": ""}
            results.append(row)
            try:
                with cand.active():
                    module = cand.build(model, examples[0], calib)
                diff = _verify(cand, module, checks, references)
                row["diff"] = diff
                limit = int8_tolerance if cand.int8 else tolerance
                row["ms"] = _time(cand, module, examples, seconds)
                if cand.name != "stock" and not diff <= limit:
                    row["status"] = f"rejected: outputs differ (limit {limit:g})"
                else:
                    row["status"] = "ok"
                    passed.append((row["ms"], cand, module, row))
                    _trim(passed)
            except Exception as e:      # noqa: BLE001 - a candidate that fails is just out
                if cand.name == "stock":
                    raise
                text = (str(e).strip().splitlines() or [""])[0]
                row["status"] = f"failed: {type(e).__name__}: {text[:80]}"
            module = None
            gc.collect()
            if verbose:
                shown = f"{row['ms']:.2f} ms, diff {row['diff']:.1e}, " if row["ms"] else ""
                print(f"  optimize: {cand.name:38s} {shown}{row['status']}", flush=True)

        # One timing each is noisy (clock speed and temperature drift): time the leaders and
        # stock a second time and decide on the average of the two.
        base = next(p for p in passed if p[1].name == "stock")
        leaders = sorted(passed, key=lambda p: p[0])[:2]
        if base not in leaders:
            leaders.append(base)
        final = []
        for ms, cand, module, row in reversed(leaders):
            row["ms"] = (ms + _time(cand, module, examples, seconds)) / 2
            final.append((row["ms"], cand, module, row))

    base = next(p for p in final if p[1].name == "stock")
    best = min(final, key=lambda p: p[0])
    if base[0] / best[0] < min_gain:
        best = base
    untraced = [p for p in passed if not p[1].traced]
    safe = min(untraced, key=lambda p: p[3]["ms"]) if untraced else base
    out = Optimized(best[1], best[2], safe[1], safe[2], shapes, results, base[0] / best[0])
    if verbose:
        print(out.report())
    return out


def _trim(passed, keep=2):
    """Keep only the modules that can still win, so that model copies do not pile up (the
    boards this runs on have about 1 GB of memory)."""
    ranked = sorted(passed, key=lambda p: p[0])
    keepers = {id(p) for p in ranked[:keep]}
    keepers |= {id(p) for p in passed if p[1].name == "stock"}
    untraced = [p for p in ranked if not p[1].traced]
    if untraced:
        keepers.add(id(untraced[0]))
    passed[:] = [p for p in passed if id(p) in keepers]
