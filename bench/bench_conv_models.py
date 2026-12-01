import sys, os, time, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from h618_torch import conv
from h618_torch import nnops as ops
torch.manual_seed(0); torch.set_num_threads(4)
print("lib available:", conv.available(), ops.available())
# ops correctness: compare one train step of BN+ReLU+maxpool net with and without patch
def tiny():
    torch.manual_seed(5)
    return nn.Sequential(nn.Conv2d(3,8,3,1,1),nn.BatchNorm2d(8),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(8,8,3,1,1),nn.BatchNorm2d(8),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(8*4*4,5))
xx=torch.randn(4,3,16,16); yy=torch.randint(0,5,(4,))
a=tiny(); b=tiny(); ops.patch(b)
for m in (a,b):
    nn.functional.cross_entropy(m(xx),yy).backward()
ge=max((p.grad-q.grad).abs().max().item() for p,q in zip(a.parameters(),b.parameters()))
re=max((a[1].running_mean-b[1].running_mean).abs().max().item(),(a[1].running_var-b[1].running_var).abs().max().item())
print("ops check: max grad err %.1e running-stat err %.1e"%(ge,re), "OK" if ge<1e-4 and re<1e-5 else "FAIL")
# gradcheck-style comparison on small shapes
for (N,Ci,Co,H,k,s,p,g) in [(2,5,7,9,3,1,1,1),(2,6,6,10,3,2,1,6),(1,4,4,12,5,1,2,4),(2,8,16,13,3,2,1,1),(2,3,5,8,1,1,0,1)]:
    x=torch.randn(N,Ci,H,H,requires_grad=True); w=torch.randn(Co,Ci//g,k,k,requires_grad=True); b=torch.randn(Co,requires_grad=True)
    y=conv.conv2d(x,w,b,s,p,1,g); y.sum().backward(); a=[t.grad.clone() for t in (x,w,b)]
    x.grad=w.grad=b.grad=None; yr=torch.nn.functional.conv2d(x,w,b,s,p,1,g); yr.sum().backward()
    e=max((y-yr).abs().max().item(),*[(u-v.grad).abs().max().item() for u,v in zip(a,(x,w,b))])
    print("check", (N,Ci,Co,H,k,s,p,g), "err %.1e"%e, "OK" if e<1e-3 else "FAIL")
def net(kind):
    L=[]
    if kind=="cnn":   # small CIFAR-like cnn
        L=[nn.Conv2d(3,32,3,1,1),nn.ReLU(),nn.Conv2d(32,32,3,1,1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,1,1),nn.ReLU(),nn.Conv2d(64,64,3,1,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,10)]
    else:             # mobilenet-ish
        def dws(i,o,s): return [nn.Conv2d(i,i,3,s,1,groups=i),nn.BatchNorm2d(i),nn.ReLU(),nn.Conv2d(i,o,1),nn.BatchNorm2d(o),nn.ReLU()]
        L=[nn.Conv2d(3,32,3,2,1),nn.BatchNorm2d(32),nn.ReLU()]+dws(32,64,1)+dws(64,128,2)+dws(128,128,1)+dws(128,256,2)+[nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(256,10)]
    return nn.Sequential(*L)
def step_ms(m,x,y,n=6):
    opt=torch.optim.SGD(m.parameters(),lr=0.01); ts=[]
    for i in range(n+2):
        t=time.perf_counter(); opt.zero_grad(); nn.functional.cross_entropy(m(x),y).backward(); opt.step(); ts.append(time.perf_counter()-t)
    ts=sorted(ts[2:]); return ts[len(ts)//2]*1000
for kind,B,R in (("cnn",16,32),("cnn",8,64),("mbnet",8,64),("mbnet",4,96)):
    torch.manual_seed(1); m=net(kind); x=torch.randn(B,3,R,R); y=torch.randint(0,10,(B,))
    base={}
    for od in (True,False):
        torch.backends.mkldnn.enabled=od; base[od]=step_ms(m,x,y)
    torch.backends.mkldnn.enabled=True
    n=conv.patch(m); mine=step_ms(m,x,y)
    n2=ops.patch(m); both=step_ms(m,x,y); ops.unpatch(m); conv.unpatch(m)
    print(f"{kind} b{B} r{R}: torch oneDNN {base[True]:.0f} ms | oneDNN-off {base[False]:.0f} ms | h618 conv ({n} patched) {mine:.0f} ms  -> {min(base.values())/mine:.2f}x | +ops ({n2}) {both:.0f} ms -> {min(base.values())/both:.2f}x", flush=True)
