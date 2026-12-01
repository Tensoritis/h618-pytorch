import os, sys, time, traceback, torch, torch.nn as nn
torch.set_num_threads(4)
print("torch", torch.__version__, "threads", torch.get_num_threads())
m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).eval()
x = torch.randn(4, 64)
t = time.time()
try:
    c = torch.compile(m)
    with torch.no_grad():
        y = c(x)
    print("compile ok in %.1fs, err %.1e" % (time.time() - t, (y - m(x)).abs().max().item()))
except Exception as e:
    s = str(e)
    print("FAILED after %.1fs: %s" % (time.time() - t, type(e).__name__))
    print(s[-2500:])
    cause = e.__cause__ or e.__context__
    while cause is not None:
        print("--- cause:", type(cause).__name__); print(str(cause)[-2500:]); cause = cause.__cause__
