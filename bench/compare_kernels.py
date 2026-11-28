#!/usr/bin/env python3
"""Compare two bench_kernels logs (before / after). Standard library only.

    python3 bench/compare_kernels.py before.log after.log

Logs may contain several runs introduced by "=== set=NAME cpus=... threads=N" lines (as the
bridge's jobs print them); cases are matched within the same set name.
"""
import sys


def load(path):
    cases, bad, run = {}, [], "-"
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("=== set="):
                run = line.split()[1][len("set="):]
                continue
            if not line.startswith("case="):
                continue
            kv = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
            if kv["case"] == "gemm":
                key = (run,) + tuple(kv[k] for k in ("prec", "path", "M", "N", "K", "threads"))
                cases[key] = float(kv["gflops"])
                if not float(kv["err"]) < 1e-3:
                    bad.append(line)
            elif kv["case"] == "layernorm" and kv["ok"] != "1":
                bad.append(line)
    return cases, bad


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    (old, old_bad), (new, new_bad) = load(sys.argv[1]), load(sys.argv[2])
    print(f"{'set':<10} {'prec':<4} {'path':<9} {'M':>4} {'N':>5} {'K':>5} {'thr':>3} "
          f"{'before':>8} {'after':>8} {'ratio':>6}")
    for key in old:
        if key in new and old[key] > 0:
            run, prec, path, M, N, K, thr = key
            print(f"{run:<10} {prec:<4} {path:<9} {M:>4} {N:>5} {K:>5} {thr:>3} "
                  f"{old[key]:>8.2f} {new[key]:>8.2f} {new[key] / old[key]:>5.2f}x")
    print("(GFLOP/s)")
    for name, bad in (("before", old_bad), ("after", new_bad)):
        print(f"wrong results {name}: {len(bad)}")
        for line in bad[:12]:
            print("   ", line)


if __name__ == "__main__":
    main()
