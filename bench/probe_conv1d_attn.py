import time, torch, torch.nn.functional as F
torch.set_num_threads(4); torch.manual_seed(0)
def med(f, n=7):
    for _ in range(2): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000
def show(n, ms, ref=None): print(f"{n:44s} {ms:8.2f} ms" + (f"  {ref/ms:5.2f}x" if ref else ""), flush=True)
for (B, C, O, L, K) in [(4, 64, 64, 1024, 3), (8, 128, 128, 256, 5), (2, 32, 64, 4000, 9), (4, 64, 64, 1024, 1)]:
    x = torch.randn(B, C, L); w = torch.randn(O, C, K); p = K // 2
    print(f"-- conv1d B{B} C{C} O{O} L{L} K{K}")
    ref = med(lambda: F.conv1d(x, w, padding=p)); show("torch conv1d (oneDNN)", ref)
    torch.backends.mkldnn.enabled = False; show("torch conv1d (oneDNN off)", med(lambda: F.conv1d(x, w, padding=p)), ref); torch.backends.mkldnn.enabled = True
    def unf():
        xp = F.pad(x, (p, p)); cols = xp.unfold(2, K, 1)          # B,C,L,K
        return (cols.permute(0, 2, 1, 3).reshape(B * L, C * K) @ w.reshape(O, C * K).t()).view(B, L, O).permute(0, 2, 1)
    show("unfold + matmul", med(unf), ref)
    def unf2():
        xp = F.pad(x, (p, p)); cols = torch.stack([xp[:, :, k:k + L] for k in range(K)], 2).reshape(B, C * K, L)
        return torch.matmul(w.reshape(O, C * K), cols)
    show("shifted-stack + batched matmul", med(unf2), ref)
    def sumk():
        xp = F.pad(x, (p, p)); out = 0
        for k in range(K): out = out + torch.matmul(w[:, :, k], xp[:, :, k:k + L])
        return out
    show("sum of K shifted matmuls", med(sumk), ref)
    x2 = x.unsqueeze(2); w2 = w.unsqueeze(2)
    show("conv2d (1,K) oneDNN", med(lambda: F.conv2d(x2, w2, padding=(0, p))), ref)
    print("  max err unfold:", float((unf() - F.conv1d(x, w, padding=p)).abs().max()), " stack:", float((unf2() - F.conv1d(x, w, padding=p)).abs().max()))
print("-- attention")
for (B, H, T, D) in [(4, 8, 64, 32), (2, 8, 256, 64), (1, 4, 512, 64)]:
    q, k, v = (torch.randn(B, H, T, D) for _ in range(3)); print(f"B{B} H{H} T{T} D{D}")
    ref = med(lambda: F.scaled_dot_product_attention(q, k, v)); show("sdpa", ref)
    def man():
        a = (q @ k.transpose(-1, -2)) * D ** -0.5
        return F.softmax(a, -1) @ v
    show("manual matmul/softmax/matmul", med(man), ref)
    show("sdpa causal", med(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)))
    def man_c():
        a = (q @ k.transpose(-1, -2)) * D ** -0.5; a = a.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
        return F.softmax(a, -1) @ v
    show("manual causal", med(man_c))
print("-- norms / misc")
img = torch.randn(8, 32, 64, 64)
show("instance_norm", med(lambda: F.instance_norm(img)))
show("group_norm(8)", med(lambda: F.group_norm(img, 8)))
a = torch.randn(1024, 1024)
show("layer_norm 1024", med(lambda: F.layer_norm(a, (1024,))))
t = torch.randint(0, 1000, (4096,)); lg = torch.randn(4096, 1000)
show("cross_entropy 4096x1000", med(lambda: F.cross_entropy(lg, t)))
show("adaptive_avg_pool 7x7", med(lambda: F.adaptive_avg_pool2d(img, 7)))
show("adaptive_max_pool 1x1", med(lambda: F.adaptive_max_pool2d(img, 1)))
show("max over dim (1,)", med(lambda: img.amax((2, 3))))
show("sum dim0 of 4096x256", med(lambda: torch.randn(4096, 256).sum(0)))
show("sigmoid 1M", med(lambda: torch.sigmoid(a)))
show("add bias+relu inplace", med(lambda: F.relu_(a.clone() + a[0])))
show("linear 512x1024x1024 fwd", med(lambda: F.linear(a[:512], a)))
show("bmm 8x128x64 @ 8x64x128", med(lambda: torch.bmm(torch.randn(8, 128, 64), torch.randn(8, 64, 128))))
