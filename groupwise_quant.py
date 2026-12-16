"""Symmetric sign / four-level quantization. Byte packing along K, groupwise FP16 scale."""
import torch

def codes(w,bits,group=128):
    if bits not in (1,2) or w.ndim!=2 or w.shape[1]%group or group%(8//bits):raise ValueError('shape/bits/group')
    z=w.float().reshape(len(w),-1,group)
    if bits==1:
        q=(z>=0).to(torch.uint8);s=z.abs().mean(-1,keepdim=True)
    else:
        s=z.abs().amax(-1,keepdim=True).clamp_min(1e-8)/3
        for _ in range(4):
            t=((z/s+3)/2).round().clamp(0,3)*2-3
            s=(z*t).sum(-1,keepdim=True).div(t.square().sum(-1,keepdim=True)).clamp_min(1e-8)
        q=((z/s+3)/2).round().clamp(0,3).to(torch.uint8)
    return q.reshape_as(w),s.squeeze(-1).half().contiguous()

def pack(q,bits):
    p=8//bits;z=q.reshape(len(q),-1,p);out=torch.zeros_like(z[:,:,0])
    for i in range(p):out.bitwise_or_(z[:,:,i]<<(i*bits))
    return out.contiguous()

def unpack(p,s,bits,group=128):
    n=8//bits; q=torch.stack([(p>>(i*bits))&((1<<bits)-1) for i in range(n)],-1).reshape(len(p),-1)
    return ((q.float().reshape(len(p),-1,group)*2-((1<<bits)-1))*s.float()[:,:,None]).reshape(len(p),-1).half()

@torch.no_grad()
def encode(w,bits,group=128,chunk=4096):
    n,k=w.shape;p=torch.empty((n,k//(8//bits)),dtype=torch.uint8,device=w.device);s=torch.empty((n,k//group),dtype=torch.float16,device=w.device)
    for lo in range(0,n,chunk):
        q,ss=codes(w[lo:lo+chunk],bits,group);p[lo:lo+chunk]=pack(q,bits);s[lo:lo+chunk]=ss
    return p,s
