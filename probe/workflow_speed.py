"""End to end through the library: fast_loader() in a training loop, and ParallelModel.

    python workflow_speed.py loader <repo>
    python workflow_speed.py parallel <repo> <model>...
"""
import os
import statistics
import subprocess
import sys
import time

from more_probe import cool


def loader():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from h618_torch import fast_loader
    torch.set_num_threads(4)

    def epoch_time(make, body):
        times = []
        for _ in range(3):
            cool()
            torch.manual_seed(1)
            t0 = time.perf_counter()
            for xb, yb in make():
                body(xb, yb)
            times.append(time.perf_counter() - t0)
        return statistics.median(times)

    for label, n, width, hidden, batch in (("16 features", 100000, 16, 64, 32), ("16 features", 100000, 16, 64, 256),
                                           ("784 features", 20000, 784, 64, 32), ("784 features", 20000, 784, 256, 128),
                                           ("3072 features", 4096, 3072, 512, 64)):
        torch.manual_seed(0)
        x, y = torch.randn(n, width), torch.randint(0, 10, (n,))
        make = lambda: DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=True)
        fetch = (epoch_time(make, lambda a, b: None), epoch_time(lambda: fast_loader(make()), lambda a, b: None))
        row = [f"fetch only {fetch[0]:6.2f} -> {fetch[1]:6.3f} s ({fetch[0] / fetch[1]:4.1f}x)"]
        for onednn in (True, False):
            torch.backends.mkldnn.enabled = onednn
            finals = []
            results = []
            for wrap in (lambda m: m, fast_loader):
                torch.manual_seed(0)
                model = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 10))
                opt = torch.optim.SGD(model.parameters(), lr=0.01)

                def body(a, b):
                    opt.zero_grad(set_to_none=True)
                    nn.functional.cross_entropy(model(a), b).backward()
                    opt.step()
                results.append(epoch_time(lambda: wrap(make()), body))
                finals.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
            same = torch.equal(finals[0], finals[1])
            row.append(f"training oneDNN {'on ' if onednn else 'off'} {results[0]:6.2f} -> {results[1]:6.2f} s "
                       f"({results[0] / results[1]:4.1f}x, weights identical: {same})")
        torch.backends.mkldnn.enabled = True
        print(f"LOADERSPEED {label:13s} n={n:<6d} b{batch:<3d} " + " | ".join(row), flush=True)


def parallel_one(key):
    import torch

    from h618_torch import ParallelModel
    from workflow_probe import _stream_model
    torch.set_num_threads(4)
    model, inputs = _stream_model(key)
    examples = []
    for seed in range(3):
        torch.manual_seed(10 + seed)
        args = inputs(1)
        examples.append(args if len(args) > 1 else args[0])
    with ParallelModel(model, examples) as pm:
        # time ordinary PyTorch and map() again, alternating, on a longer queue
        queue = [examples[i % 3] for i in range(max(24, min(600, int(pm.results[0]["rate"] * 4))))]
        rates = {"ordinary": [], "map": []}
        for _ in range(2):
            for which in ("ordinary", "map"):
                cool()
                t0 = time.perf_counter()
                if which == "map":
                    pm.map(queue)
                else:
                    with torch.inference_mode():
                        for item in queue:
                            model(*(item if isinstance(item, tuple) else (item,)))
                rates[which].append(len(queue) / (time.perf_counter() - t0))
        a, b = statistics.mean(rates["ordinary"]), statistics.mean(rates["map"])
        print(pm.report(), flush=True)
        print(f"PARALLEL {key:14s} ordinary {a:9.2f} -> map() {b:9.2f} inputs/s  {b / a:5.2f}x  chose: {pm.name}",
              flush=True)


if __name__ == "__main__":
    command, repo = sys.argv[1], os.path.abspath(sys.argv[2])
    sys.path[:0] = [repo, os.path.join(repo, "bench"), os.path.join(repo, "probe")]
    if command == "loader":
        loader()
    elif command == "parallel-one":
        parallel_one(sys.argv[3])
    else:
        for key in sys.argv[3:]:
            cool()
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "parallel-one", repo, key], timeout=900)
            if p.returncode:
                print(f"PARALLEL {key} failed with exit code {p.returncode}", flush=True)
