"""Correctness and speed of the NEON convolution (libh618_conv.so) against torch, one layer at a time."""
import ctypes, os, sys, time, statistics
import torch, torch.nn.functional as F
torch.set_num_threads(4)
lib = ctypes.CDLL(os.environ.get("H618_CONV_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "csrc", "libh618_conv.so"))
P = ctypes.c_void_p
def ptr(t): return ctypes.c_void_p(t.data_ptr())
def fwd(x, w, b, s, p, relu=0, nth=4):
    N, Ci, H, W = x.shape; Co, _, KH, KW = w.shape
    OH = (H + 2*p - KH)//s + 1; OW = (W + 2*p - KW)//s + 1
    y = torch.empty(N, Co, OH, OW)
    rc = lib.h618conv_forward(ptr(x), ptr(w), ptr(b) if b is not None else None, ptr(y), N, Ci, H, W, Co, KH, KW, s, s, p, p, 1, 1, relu, nth)
    assert rc == 0, rc
    return y
def bwd_in(dy, w, x_shape, s, p, nth=4):
    N, Ci, H, W = x_shape; Co, _, KH, KW = w.shape; OH, OW = dy.shape[2:]
    dx = torch.empty(x_shape)
    rc = lib.h618conv_backward_input(ptr(dy), ptr(w), ptr(dx), N, Ci, H, W, Co, KH, KW, s, s, p, p, 1, 1, OH, OW, nth)
    assert rc == 0, rc
    return dx
def bwd_w(x, dy, w_shape, s, p, nth=4):
    N, Ci, H, W = x.shape; Co, _, KH, KW = w_shape; OH, OW = dy.shape[2:]
    dw = torch.empty(w_shape)
    rc = lib.h618conv_backward_weight(ptr(x), ptr(dy), ptr(dw), N, Ci, H, W, Co, KH, KW, s, s, p, p, 1, 1, OH, OW, nth)
    assert rc == 0, rc
    return dw
def med(f, n=7):
    f(); f(); ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3
shapes = [  # N Cin H W Cout k s p
    (1, 32, 112, 112, 32, 3, 1, 1), (1, 64, 56, 56, 64, 3, 1, 1), (1, 128, 28, 28, 128, 3, 1, 1),
    (1, 256, 14, 14, 256, 3, 1, 1), (1, 64, 56, 56, 128, 1, 1, 0), (1, 256, 14, 14, 512, 1, 1, 0),
    (4, 16, 32, 32, 32, 3, 1, 1), (1, 32, 112, 112, 64, 3, 2, 1), (4, 3, 64, 64, 32, 3, 2, 1),
    (4, 32, 32, 32, 64, 3, 2, 1), (4, 64, 16, 16, 64, 3, 1, 1)]
print(f"{'layer':44s} {'fwd torch/oneDNN-off/h618 ms':>34s} {'bwd(dx+dw) torch/off/h618 ms':>34s}")
for (N, Ci, H, W, Co, k, s, p) in shapes:
    x = torch.randn(N, Ci, H, W); w = torch.randn(Co, Ci, k, k) * 0.1; b = torch.randn(Co)
    dy = torch.randn_like(F.conv2d(x, w, b, s, p))
    ok = True
    y = fwd(x, w, b, s, p); ref = F.conv2d(x, w, b, s, p); e1 = (y - ref).abs().max().item()
    xg = x.clone().requires_grad_(); wg = w.clone().requires_grad_()
    F.conv2d(xg, wg, b, s, p).backward(dy)
    e2 = (bwd_in(dy, w, x.shape, s, p) - xg.grad).abs().max().item(); e3 = (bwd_w(x, dy, w.shape, s, p) - wg.grad).abs().max().item()
    sc = max(1.0, ref.abs().max().item())
    ok = e1 < 1e-3 * sc and e2 < 1e-3 * max(1, xg.grad.abs().max().item()) and e3 < 1e-3 * max(1, wg.grad.abs().max().item())
    res = []
    for onednn in (True, False):
        torch.backends.mkldnn.enabled = onednn
        def tf(): F.conv2d(x, w, b, s, p)
        def tb():
            xg.grad = None; wg.grad = None; F.conv2d(xg, wg, b, s, p).backward(dy)
        res.append((med(tf), med(tb)))
    torch.backends.mkldnn.enabled = True
    hf = med(lambda: fwd(x, w, b, s, p)); hb = med(lambda: (bwd_in(dy, w, x.shape, s, p), bwd_w(x, dy, w.shape, s, p)))
    best_f = min(res[0][0], res[1][0]); best_b = min(res[0][1], res[1][1])
    name = f"b{N} {Ci}->{Co} {H}x{W} k{k} s{s}"
    print(f"{name:44s} {res[0][0]:8.1f} {res[1][0]:8.1f} {hf:8.1f} ({best_f/hf:4.2f}x)   {res[0][1]:8.1f} {res[1][1]:8.1f} {hb:8.1f} ({best_b/hb:4.2f}x)  {'ok' if ok else 'MISMATCH %.1e %.1e %.1e' % (e1, e2, e3)}", flush=True)

if os.environ.get("DW", "1") == "1":
    def dwf(x, w, b, s, p, relu=0, nth=4):
        N, C, H, W = x.shape; K = w.shape[2]; OH = (H + 2*p - K)//s + 1; OW = (W + 2*p - K)//s + 1
        y = torch.empty(N, C, OH, OW); rc = lib.h618dw_forward(ptr(x), ptr(w), ptr(b), ptr(y), N, C, H, W, K, K, s, s, p, p, relu, nth); assert rc == 0; return y
    def dwi(dy, w, xs, s, p, nth=4):
        N, C, H, W = xs; K = w.shape[2]; dx = torch.empty(xs); rc = lib.h618dw_backward_input(ptr(dy), ptr(w), ptr(dx), N, C, H, W, K, K, s, s, p, p, dy.shape[2], dy.shape[3], nth); assert rc == 0; return dx
    def dww(x, dy, ws, s, p, nth=4):
        N, C, H, W = x.shape; K = ws[2]; dw = torch.empty(ws); rc = lib.h618dw_backward_weight(ptr(x), ptr(dy), ptr(dw), N, C, H, W, K, K, s, s, p, p, dy.shape[2], dy.shape[3], nth); assert rc == 0; return dw
    print("\ndepthwise                                         fwd torch/off/h618 ms                 bwd(dx+dw) torch/off/h618 ms")
    for (N, C, H, W, k, s, p) in [(1, 32, 112, 112, 3, 1, 1), (1, 64, 112, 112, 3, 2, 1), (1, 128, 56, 56, 3, 1, 1), (1, 256, 14, 14, 3, 1, 1),
                                  (4, 64, 32, 32, 3, 1, 1), (4, 128, 16, 16, 3, 2, 1), (4, 96, 24, 24, 5, 1, 2), (4, 32, 48, 48, 3, 2, 1)]:
        x = torch.randn(N, C, H, W); w = torch.randn(C, 1, k, k) * 0.3; b = torch.randn(C)
        ref = F.conv2d(x, w, b, s, p, 1, C); dy = torch.randn_like(ref)
        xg = x.clone().requires_grad_(); wg = w.clone().requires_grad_(); F.conv2d(xg, wg, b, s, p, 1, C).backward(dy)
        e1 = (dwf(x, w, b, s, p) - ref).abs().max().item(); e2 = (dwi(dy, w, x.shape, s, p) - xg.grad).abs().max().item(); e3 = (dww(x, dy, w.shape, s, p) - wg.grad).abs().max().item()
        ok = e1 < 1e-3 * max(1, ref.abs().max().item()) and e2 < 1e-3 * max(1, xg.grad.abs().max().item()) and e3 < 1e-3 * max(1, wg.grad.abs().max().item())
        res = []
        for onednn in (True, False):
            torch.backends.mkldnn.enabled = onednn
            def tb():
                xg.grad = None; wg.grad = None; F.conv2d(xg, wg, b, s, p, 1, C).backward(dy)
            res.append((med(lambda: F.conv2d(x, w, b, s, p, 1, C)), med(tb)))
        torch.backends.mkldnn.enabled = True
        hf = med(lambda: dwf(x, w, b, s, p)); hb = med(lambda: (dwi(dy, w, x.shape, s, p), dww(x, dy, w.shape, s, p)))
        bf = min(res[0][0], res[1][0]); bb = min(res[0][1], res[1][1])
        print(f"{('b%d C%d %dx%d k%d s%d' % (N, C, H, W, k, s)):44s} {res[0][0]:8.1f} {res[1][0]:8.1f} {hf:8.1f} ({bf/hf:4.2f}x)   {res[0][1]:8.1f} {res[1][1]:8.1f} {hb:8.1f} ({bb/hb:4.2f}x)  {'ok' if ok else 'MISMATCH %.1e %.1e %.1e' % (e1, e2, e3)}", flush=True)
