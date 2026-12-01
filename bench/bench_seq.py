import os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import seq
torch.set_num_threads(4); torch.manual_seed(0)
def med(f, n=7):
    for _ in range(2): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
for (B, C, O, L, K, g) in [(4, 64, 64, 1024, 3, 1), (8, 128, 128, 256, 5, 1), (2, 32, 64, 4000, 9, 1), (4, 64, 64, 1024, 1, 1), (8, 64, 128, 512, 3, 1), (4, 64, 64, 2048, 5, 1), (4, 32, 32, 3000, 11, 1), (4, 64, 64, 1024, 5, 64)]:
    x = torch.randn(B, C, L); w = torch.randn(O, C // g, K) * .1; b = torch.randn(O); p = K // 2
    def run(fn, grad):
        def r():
            xs = x.clone().requires_grad_() if grad else x
            y = fn(xs, w, b, 1, p, 1, g)
            if grad: y.sum().backward()
        return r
    for grad in (False, True):
        tt = med(run(F.conv1d, grad)); to = med(run(seq.conv1d, grad))
        print(f"B{B} C{C} O{O} L{L} K{K} g{g} {'fwd+bwd' if grad else 'fwd    '} torch {tt:7.2f} | ours {to:7.2f} | {tt/to:4.2f}x", flush=True)
