"""Whole training steps (forward, backward, optimizer): what do oneDNN off and
fuse_optimizer() give together?

    python train_speed.py <repo> <model:batch>...
"""
import os
import statistics
import subprocess
import sys
import time

from more_probe import cool

CONFIGS = ("default", "onednn-off", "fused", "onednn-off+fused")


def one(repo, spec, optimizer):
    import torch
    sys.path[:0] = [repo, os.path.join(repo, "bench")]
    import bench_models as bm
    import h618_torch
    torch.set_num_threads(4)
    key, batch = spec.split(":")
    batch = int(batch)
    _title, build, inputs, _ib, _tb, loss_fn = bm.CASES[key]

    def make(config):
        torch.manual_seed(0)
        model = build().train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = (torch.optim.AdamW(params, lr=1e-5) if optimizer == "adamw"
               else torch.optim.SGD(params, lr=1e-5, momentum=0.9))
        if "fused" in config:
            h618_torch.fuse_optimizer(opt)
        return model, params, opt

    torch.manual_seed(1)
    args = inputs(batch)
    times = {c: [] for c in CONFIGS}
    losses, shares = {}, {}
    # one model per configuration, built in turn so that memory is shared by at most one
    for config in CONFIGS:
        cool()
        torch.backends.mkldnn.enabled = "onednn-off" not in config
        model, params, opt = make(config)
        torch.manual_seed(2)

        def step():
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*args), batch)
            loss.backward()
            t0 = time.perf_counter()
            opt.step()
            return loss.item(), time.perf_counter() - t0

        losses[config] = [step()[0] for _ in range(3)]
        spent = 0.0
        while len(times[config]) < 5 or (spent < 4.0 and len(times[config]) < 100):
            t0 = time.perf_counter()
            _, inside = step()
            times[config].append(time.perf_counter() - t0)
            shares.setdefault(config, []).append(inside)
            spent += times[config][-1]
        if "fused" in config:
            stats = h618_torch.fused_stats(opt)
            assert stats["unfused"] == 0, stats
        del model, params, opt, step
    med = {c: statistics.median(v) * 1e3 for c, v in times.items()}
    cells = "  ".join(f"{c} {med[c]:8.1f} (opt {statistics.median(shares[c]) * 1e3:6.1f})" for c in CONFIGS)
    drift = max(abs(a - b) for c in CONFIGS for a, b in zip(losses[c], losses["default"]))
    print(f"TRAIN {key:9s} b{batch:<3d} {optimizer:5s} {cells} ms | best/default "
          f"{med['default'] / min(med.values()):.2f}x | fused alone {med['default'] / med['fused']:.2f}x, "
          f"on top of oneDNN off {med['onednn-off'] / med['onednn-off+fused']:.2f}x | "
          f"first 3 losses differ by {drift:.1e}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        for spec in sys.argv[2:]:
            for optimizer in ("adamw", "sgd"):
                p = subprocess.run([sys.executable, os.path.abspath(__file__), "one",
                                    os.path.abspath(sys.argv[1]), spec, optimizer], timeout=900)
                if p.returncode:
                    print(f"TRAIN {spec} {optimizer} failed with exit code {p.returncode}", flush=True)
