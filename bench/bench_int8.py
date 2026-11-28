#!/usr/bin/env python3
"""INT8 inference on whole models: PyTorch fp32 and dynamic INT8 against h618_torch.

    python3 bench/bench_int8.py
    H618_OPTS=wf16=1 python3 bench/bench_int8.py --modes torch,kernels    # fp16 weights

Modes
  torch        stock PyTorch, float32
  torch-int8   stock PyTorch with torch.ao dynamic quantization (--engine)
  kernels      h618_torch fast_mode(), calibrated threshold, float32 (or fp16 weights)
  int8         h618_torch quantize_int8(), with fast_mode() for everything else

Only one copy of a model is alive at a time (a 1 GB board cannot hold four), so the modes
take turns over several rounds and each turn rebuilds its model. "diff" is the relative
difference of the output from PyTorch's float32 output. Weights are random and inputs
synthetic: this measures speed and numerical error, not model accuracy.
"""
import argparse
import contextlib
import gc
import json
import os
import statistics
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import torch  # noqa: E402

import bench_models as bm  # noqa: E402
import h618_torch  # noqa: E402
from h618_torch import wcache  # noqa: E402

ROWS = [("linear", 1), ("linear", 8), ("linear", 64), ("mlp", 1), ("mlp", 32),
        ("llm-decode", 1), ("encoder", 1), ("vit", 1)]
MODES = ("torch", "torch-int8", "kernels", "int8")


def prepare(case, mode, engine):
    torch.manual_seed(0)
    model = bm.CASES[case][1]().eval()
    if case == "linear":                      # a bare module cannot be replaced in place
        model = torch.nn.Sequential(model)
    if mode == "torch-int8":
        torch.backends.quantized.engine = engine
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8,
                                                   inplace=True)
    elif mode == "int8":
        h618_torch.quantize_int8(model)
    gc.collect()
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--engine", default="onednn", help="torch's quantized engine")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--budget", type=float, default=2.0, help="seconds per turn")
    p.add_argument("--cooldown", type=float, default=12.0)
    p.add_argument("--json")
    args = p.parse_args()
    modes = args.modes.split(",")
    torch.set_num_threads(args.threads)
    h618_torch.set_threads(args.threads)
    dispatch = bm.Dispatch(16384)
    dispatch.calibrate(args.threads)
    rows = []
    print(f"torch {torch.__version__}, {args.threads} threads, "
          f"H618_OPTS={os.environ.get('H618_OPTS', '')!r}, engine {args.engine}")
    for case, batch in ROWS:
        title, _build, make_inputs = bm.CASES[case][:3]
        torch.manual_seed(1)
        inputs = make_inputs(batch)
        times = {m: [] for m in modes}
        diffs, errors, reference = {}, {}, None
        for _round in range(args.rounds):
            for mode in modes:
                if mode in errors:
                    continue
                time.sleep(args.cooldown)
                try:
                    model = prepare(case, mode, args.engine)
                    wcache.clear()
                    route = (dispatch("auto", args.threads) if mode in ("kernels", "int8")
                             else contextlib.nullcontext())
                    dispatch.current = None
                    with route, torch.no_grad():
                        out = model(*inputs).float().clone()       # also the warm-up
                        times[mode] += bm.timed(lambda: model(*inputs), args.budget)
                    if mode == "torch":
                        reference = out
                    if reference is not None:
                        diffs[mode] = bm.rel_diff(out, reference)
                except Exception as e:  # noqa: BLE001 - report and carry on
                    errors[mode] = f"{type(e).__name__}: {e}"[:300]
                model = out = None
                wcache.clear()
                gc.collect()
        ms = {m: statistics.median(t) * 1e3 for m, t in times.items() if t}
        temp = bm.temperatures()
        cells = []
        for m in modes:
            if m in errors:
                cells.append(f"{m}: {errors[m]}")
            elif m in ms:
                speed = f" {ms['torch'] / ms[m]:.2f}x" if "torch" in ms and m != "torch" else ""
                diff = f" diff {diffs[m]:.1e}" if m != "torch" and m in diffs else ""
                cells.append(f"{m} {ms[m]:.2f} ms{speed}{diff}")
        print(f"{title} | batch {batch} | " + " | ".join(cells)
              + (f" | {temp:.0f} C" if temp else ""), flush=True)
        rows.append({"model": case, "batch": batch, "ms": ms, "diff": diffs, "errors": errors,
                     "temp_c": temp})
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"torch": torch.__version__, "threads": args.threads,
                       "opts": os.environ.get("H618_OPTS", ""), "engine": args.engine,
                       "build": h618_torch.build_info(), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
