"""Which stock-PyTorch options (and h618_torch) speed up arbitrary models on this board?

One (model, option) per process, because several options are environment variables that torch
reads at start-up.

    python sweep.py one <model> <batch> <infer|train> <option> <reference.pt> <repo>
    python sweep.py drive <results.jsonl> <repo> <infer|train> <model:batch>...
"""
import json
import os
import resource
import statistics
import subprocess
import sys
import time
import traceback

ENV = {
    "thp": {"THP_MEM_ALLOC_ENABLE": "1"},
    "hugetlb": {"GLIBC_TUNABLES": "glibc.malloc.hugetlb=1"},
    "keep-heap": {"GLIBC_TUNABLES": "glibc.malloc.mmap_threshold=134217728:glibc.malloc.trim_threshold=268435456"},
    "lru-cache": {"LRU_CACHE_CAPACITY": "1024"},
    "compile-freeze": {"TORCHINDUCTOR_FREEZING": "1"},
    "h618-wf16": {"H618_OPTS": "wf16=1"},
    "h618-fwd": {"H618_MIN_MACS": "16384"},
    "mm-env": {"TORCH_MKLDNN_MATMUL_MIN_DIM": "1000000"},
}
INFER = ["base", "thp", "hugetlb", "keep-heap", "lru-cache", "no-onednn", "channels-last", "fuse-bn",
         "jit-freeze", "jit-onednn", "compile", "compile-freeze", "h618", "h618-wf16",
         "int8dyn-onednn", "int8dyn-qnnpack", "int8static-onednn", "int8static-qnnpack", "base-again"]
TRAIN = ["base", "thp", "hugetlb", "keep-heap", "channels-last", "compile", "h618", "h618-fwd", "base-again"]


def temp():
    best = 0
    for i in range(8):
        try:
            best = max(best, int(open(f"/sys/class/thermal/thermal_zone{i}/temp").read()) // 1000)
        except (OSError, ValueError):
            pass
    return best


class Skip(Exception):
    pass


def extra_models(torch, nn):
    def dw(cin, cout, stride):
        return nn.Sequential(nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin),
                             nn.ReLU(), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())

    def mobilenet():
        layers = [nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU()]
        c = 32
        for out, s in [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2)] + [(512, 1)] * 5 + [(1024, 2), (1024, 1)]:
            layers.append(dw(c, out, s))
            c = out
        return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 1000))

    class StockEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            layer = nn.TransformerEncoderLayer(256, 4, 1024, batch_first=True, dropout=0.0)
            self.enc = nn.TransformerEncoder(layer, 4)

        def forward(self, x):
            return self.enc(x)

    return {
        "mobilenet": (mobilenet, lambda B: (torch.randn(B, 3, 224, 224),)),
        "nn-transformer": (StockEncoder, lambda B: (torch.randn(B, 128, 256),)),
    }


def one(model_key, batch, phase, option, ref_path, repo):
    import torch
    import torch.nn as nn
    sys.path[:0] = [repo, os.path.join(repo, "bench")]
    import bench_models as bm
    torch.set_num_threads(4)
    torch.manual_seed(0)
    extra = extra_models(torch, nn)
    if model_key in extra:
        build, inputs = extra[model_key]
        loss_fn = None
    else:
        _t, build, inputs, _ib, _tb, loss_fn = bm.CASES[model_key]
    model = build()
    model = model.train() if phase == "train" else model.eval()
    torch.manual_seed(1)
    args = inputs(batch)
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    mode = None

    parts = option.split("+")                  # "a+b" applies a, then b
    for option in parts:
        if option == "no-onednn":
            torch.backends.mkldnn.enabled = False
        elif option == "channels-last":
            if not convs or args[0].dim() != 4:
                raise Skip("no 4-D convolution input")
            model = model.to(memory_format=torch.channels_last)
            args = (args[0].contiguous(memory_format=torch.channels_last),) + tuple(args[1:])
        elif option == "fuse-bn":
            if not any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
                raise Skip("no BatchNorm")
            from torch.fx.experimental.optimization import fuse
            model = fuse(model)
        elif option in ("jit-freeze", "jit-onednn"):
            if option == "jit-onednn":
                torch.jit.enable_onednn_fusion(True)
            with torch.no_grad():
                traced = torch.jit.trace(model, args, check_trace=False)
                model = torch.jit.freeze(traced)
                if option == "jit-freeze":
                    model = torch.jit.optimize_for_inference(model)
        elif option in ("compile", "compile-freeze"):
            model = torch.compile(model)
        elif option in ("h618", "h618-wf16", "h618-fwd"):
            import h618_torch
            mode = h618_torch.fast_mode()
        elif option.startswith("int8dyn-"):
            torch.backends.quantized.engine = option.split("-")[1]
            kinds = {nn.Linear, nn.LSTM}
            if not any(type(m) in kinds for m in model.modules()):
                raise Skip("no Linear or LSTM")
            model = torch.ao.quantization.quantize_dynamic(model, kinds, dtype=torch.qint8)
        elif option.startswith("int8static-"):
            if not convs:
                raise Skip("static INT8 is tried on convolution models only")
            engine = option.split("-")[1]
            torch.backends.quantized.engine = engine
            from torch.ao.quantization import get_default_qconfig_mapping
            from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
            prepared = prepare_fx(model, get_default_qconfig_mapping(engine), args)
            with torch.no_grad():
                for seed in range(4):             # calibration on the same kind of random input
                    torch.manual_seed(100 + seed)
                    prepared(*inputs(batch))
                torch.manual_seed(1)
                prepared(*args)
            model = convert_fx(prepared)
    option = "+".join(parts)

    import contextlib
    ctx = mode if mode is not None else contextlib.nullcontext()
    with ctx:
        if phase == "infer":
            def step():
                with torch.inference_mode() if "jit" not in option else torch.no_grad():
                    return model(*args)
        else:
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.SGD(params, lr=1e-5)

            def step():
                opt.zero_grad(set_to_none=True)
                loss_fn(model(*args), batch).backward()
                opt.step()
        t0 = time.perf_counter()
        torch.manual_seed(2)
        if phase == "infer":
            value = step()
            value = value.detach().clone() if torch.is_tensor(value) else value[0].detach().clone()
        else:
            loss_fn(model(*args), batch).backward()
            value = torch.cat([p.grad.detach().flatten().double() for p in params if p.grad is not None])
        first = time.perf_counter() - t0
        for _ in range(3):
            step()
        times, spent = [], 0.0
        while len(times) < 5 or (spent < 1.5 and len(times) < 300):
            t0 = time.perf_counter()
            step()
            times.append(time.perf_counter() - t0)
            spent += times[-1]
    diff = None
    if option == "base" and not os.path.exists(ref_path):
        torch.save(value, ref_path)
    if os.path.exists(ref_path):
        ref = torch.load(ref_path)
        diff = ((value.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-30)).item()
    return {"ms": statistics.median(times) * 1e3, "first_s": first, "reps": len(times), "diff": diff,
            "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}


def drive(out_path, repo, phase, specs):
    options = INFER if phase == "infer" else TRAIN
    if os.environ.get("SWEEP_OPTIONS"):
        options = os.environ["SWEEP_OPTIONS"].split(",")
    for spec in specs:
        model, batch = spec.split(":")
        ref = f"/tmp/sweep-{os.getpid()}-{model}-{batch}-{phase}.pt"
        for option in options:
            waited = time.time()
            time.sleep(3)
            while temp() > 50 and time.time() - waited < 90:
                time.sleep(3)
            real = "base" if option == "base-again" else option
            env = dict(os.environ)
            for part in real.split("+"):
                env.update(ENV.get(part, {}))
            start = temp()
            try:
                p = subprocess.run([sys.executable, os.path.abspath(__file__), "one", model, batch, phase,
                                    real, ref, repo], env=env, capture_output=True, text=True, timeout=420)
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                if line:
                    res = json.loads(line[-1][7:])
                else:
                    tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or [""]
                    res = {"error": f"exit {p.returncode}: {tail[0][:200]}"}
            except subprocess.TimeoutExpired:
                res = {"error": "over 420 s"}
            res.update(model=model, batch=int(batch), phase=phase, option=option, temp_start=start, temp_end=temp())
            with open(out_path, "a") as f:
                f.write(json.dumps(res) + "\n")
            what = (f"{res['ms']:9.2f} ms  diff {res['diff'] if res['diff'] is None else format(res['diff'], '.1e')}"
                    f"  first {res['first_s']:.1f}s  peak {res['peak_mb']} MB") if "ms" in res else res.get("skip") or res["error"]
            print(f"{phase} {model:15s} b{batch:<4s} {option:19s} {what}  {start}->{res['temp_end']}C", flush=True)
        if os.path.exists(ref):
            os.remove(ref)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        try:
            result = one(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7])
        except Skip as e:
            result = {"skip": f"skipped: {e}"}
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            result = {"error": f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else ''}"}
        print("RESULT " + json.dumps(result), flush=True)
    else:
        drive(sys.argv[2], os.path.abspath(sys.argv[3]), sys.argv[4], sys.argv[5:])
