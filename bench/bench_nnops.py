import ctypes, os, time, torch, torch.nn.functional as F
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "csrc", "libh618_ops.so"))
P = lambda t: ctypes.c_void_p(t.data_ptr()) if t is not None else None
torch.set_num_threads(4)
def med(f, n=9):
    for _ in range(2): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
print("fused BN(train)+ReLU fwd+bwd           torch ms   h618 ms")
for (N, C, H) in [(8, 32, 64), (8, 64, 32), (4, 128, 28), (16, 16, 32), (4, 256, 14), (8, 64, 56)]:
    x = torch.randn(N, C, H, H); g = torch.rand(C) + .5; b = torch.randn(C); dy = torch.randn(N, C, H, H); HW = H * H
    xg = x.clone().requires_grad_(); gg = g.clone().requires_grad_(); bg = b.clone().requires_grad_()
    def tf():
        xg.grad = gg.grad = bg.grad = None
        F.relu(F.batch_norm(xg, None, None, gg, bg, True, 0.1, 1e-5)).backward(dy)
    y = torch.empty_like(x); m = torch.empty(C); iv = torch.empty(C); dx = torch.empty_like(x); dg = torch.empty(C); db = torch.empty(C)
    def hf():
        lib.h618_bn_relu_forward(P(x), P(g), P(b), ctypes.c_float(1e-5), P(y), P(m), P(iv), N, C, HW, 1, 4)
        lib.h618_bn_relu_backward(P(dy), P(x), P(y), P(g), P(m), P(iv), P(dx), P(dg), P(db), N, C, HW, 1, 4)
    tf(); hf()
    e = max((dx - xg.grad).abs().max().item(), (dg - gg.grad).abs().max().item() / max(1, gg.grad.abs().max().item()), (db - bg.grad).abs().max().item() / max(1, bg.grad.abs().max().item()))
    a = med(tf); c = med(hf); print(f"N{N} C{C} {H}x{H}                         {a:8.2f} {c:8.2f} ({a/c:4.2f}x) err {e:.1e}", flush=True)
print("maxpool2x2 fwd+bwd")
for (N, C, H) in [(8, 32, 64), (8, 64, 32), (16, 16, 32), (4, 128, 28)]:
    x = torch.randn(N, C, H, H); dy = torch.randn(N, C, H // 2, H // 2); xg = x.clone().requires_grad_()
    def tf():
        xg.grad = None; F.max_pool2d(xg, 2).backward(dy)
    y = torch.empty(N, C, H // 2, H // 2); ix = torch.empty(N, C, H // 2, H // 2, dtype=torch.uint8); dx = torch.empty_like(x)
    def hf():
        lib.h618_maxpool2_forward(P(x), P(y), P(ix), N * C, H, H, 4); lib.h618_maxpool2_backward(P(dy), P(ix), P(dx), N * C, H, H, 4)
    tf(); hf(); e = (dx - xg.grad).abs().max().item()
    a = med(tf); c = med(hf); print(f"N{N} C{C} {H}x{H}                         {a:8.2f} {c:8.2f} ({a/c:4.2f}x) err {e:.1e}", flush=True)
