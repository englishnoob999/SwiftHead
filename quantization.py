"""Alternating least squares W ~= row_scale * Q * column_scale.
Row scales may be per K group. Optional diagonal activation-weighted loss.
"""
import torch

SUPPORTED_BITS = (1.0, 1.125, 1.25, 1.5, 2.0, 3.0)
DEFAULT_BITS = 1.25
DEFAULT_CANDIDATES = 2048


def bit_partition(k, bits):
    """Exact nominal width; both partitions must be aligned to 32 channels."""
    if bits not in SUPPORTED_BITS:
        raise ValueError(f'unsupported SwiftHead bit width {bits}; choose {SUPPORTED_BITS}')
    if k <= 0 or k % 32:
        raise ValueError('K must be positive and divisible by 32')
    if bits in (1, 2, 3):
        return (k,), (int(bits),)
    # All supported fractions have exact binary representations.
    n2 = int(k * (bits - 1))
    if n2 != k * (bits - 1) or n2 % 32 or (k - n2) % 32 or not 0 < n2 < k:
        alignment = {1.125: 256, 1.25: 128, 1.5: 64}[bits]
        raise ValueError(f'{bits:g}-bit requires K divisible by {alignment}; no silent rounding')
    return (k - n2, n2), (1, 2)

def pack(q,bits):
    p=8//bits;z=q.reshape(len(q),-1,p);out=torch.zeros_like(z[:,:,0])
    for i in range(p):out.bitwise_or_(z[:,:,i]<<(i*bits))
    return out.contiguous()



@torch.no_grad()
def encode(w,bits,group=128,iters=6,chunk=2048,dual=True,importance=None,loss_p=2):
    n,k=w.shape
    if loss_p not in (2,3,4):raise ValueError('loss_p must be 2, 3 or 4')
    if bits not in (1,2,3) or k%group or group%8 or iters<1:raise ValueError('invalid quantization config')
    levels=(1<<bits)-1
    importance=torch.ones(k,device=w.device) if importance is None else importance.to(device=w.device,dtype=torch.float32)
    if importance.shape!=(k,) or not torch.isfinite(importance).all() or (importance<=0).any():raise ValueError("invalid importance")
    h=importance.reshape(-1,group)
    beta=torch.ones(k,device=w.device,dtype=torch.float32)
    alpha=torch.ones((n,k//group),device=w.device,dtype=torch.float32)
    def quant(z,a,b):
        return ((z/(a[:,:,None]*b[None,:,:]).clamp_min(1e-12)+levels)/2).round().clamp(0,levels)*2-levels
    def robust(z, approx):
        return (z-approx).abs().clamp_min(1e-8).pow(loss_p-2)
    for epoch in range(iters):
        num=torch.zeros(k,device=w.device);den=torch.zeros_like(num);b=beta.reshape(-1,group)
        for lo in range(0,n,chunk):
            z=w[lo:lo+chunk].float().reshape(-1,k//group,group)
            a=alpha[lo:lo+len(z)]
            if epoch==0:a.copy_((z.abs().mean(-1)/max(1,levels/2)).clamp_min(1e-8))
            q=quant(z,a,b);qb=q*b
            rw=h if loss_p==2 else h*robust(z,a[:,:,None]*qb)
            new_a=((z*qb*rw).sum(-1)/(qb.square()*rw).sum(-1).clamp_min(1e-20)).clamp_min(1e-8)
            a.copy_(new_a if loss_p==2 else a.lerp(new_a,1/(loss_p-1)))
            qa=q*a[:,:,None]
            if loss_p==2:
                num+=(z*qa).sum(0).flatten();den+=qa.square().sum(0).flatten()
            else:
                cw=robust(z,qa*b) # channel importance cancels for fixed channel
                num+=(z*qa*cw).sum(0).flatten();den+=(qa.square()*cw).sum(0).flatten()
        if dual:
            new_beta=(num/den.clamp_min(1e-20)).clamp_min(1e-6)
            beta=new_beta if loss_p==2 else beta.lerp(new_beta,1/(loss_p-1))
            norm=beta.mean().clamp_min(1e-8);beta/=norm;alpha*=norm
    beta=beta.half().float();b=beta.reshape(-1,group)
    planes=torch.empty((bits,n,k//8),dtype=torch.uint8,device=w.device)
    for lo in range(0,n,chunk):
        z=w[lo:lo+chunk].float().reshape(-1,k//group,group);a=alpha[lo:lo+len(z)]
        q=quant(z,a,b);qb=q*b
        rw=h if loss_p==2 else h*robust(z,a[:,:,None]*qb)
        new_a=((z*qb*rw).sum(-1)/(qb.square()*rw).sum(-1).clamp_min(1e-20)).clamp_min(1e-8)
        a.copy_(new_a if loss_p==2 else a.lerp(new_a,1/(loss_p-1)))
        q=quant(z,a.half().float(),b);code=((q+levels)/2).to(torch.uint8).reshape(-1,k)
        for bit in range(bits):planes[bit,lo:lo+len(z)]=pack((code>>bit)&1,1)
    return planes.contiguous(),alpha.half().contiguous(),beta.half().contiguous()

def reference(x,p,a,b):
    bits,n,k8=p.shape;k=k8*8;g=k//a.shape[1]
    q=sum((torch.stack([(p[i]>>j)&1 for j in range(8)],-1).reshape(n,k).float()*2-1)*(1<<i) for i in range(bits))
    return (((x.float()*b.float())@ (q*a.float().repeat_interleave(g,1)).T)).to(x.dtype)

def decode_rows(h,lo,hi):
    p=h.packed[:,lo:hi];n=hi-lo
    q=sum((torch.stack([(p[i]>>j)&1 for j in range(8)],-1).reshape(n,h.k).float()*2-1)*(1<<i) for i in range(h.bits))
    return q*h.scales[lo:hi].float()*h.beta.float()


def make(w,bits,iters,importance,loss_p=2):
    h=torch.nn.Module();h.n,h.k=w.shape;h.vocab=h.n;h.bits=bits;h.group=h.k
    p,a,b=encode(w,bits,h.k,iters,importance=importance,loss_p=loss_p)
    for name,val in [('packed',p),('scales',a),('beta',b)]:h.register_buffer(name,val)
    return h

@torch.inference_mode()
def scores(w,method,iters=6,chunk=2048,importance=None,*,fit_importance=None,loss_p=2):
    if method not in METHODS:raise ValueError(method)
    n,k=w.shape
    imp=torch.ones(k,device=w.device) if importance is None else importance.to(device=w.device,dtype=torch.float32)
    if imp.shape!=(k,) or not torch.isfinite(imp).all() or (imp<=0).any():raise ValueError("invalid importance")
    if method=='uniform':return torch.zeros_like(imp)
    e=torch.zeros_like(imp);norm=torch.zeros_like(imp);gain=torch.zeros_like(imp)
    fit_imp=imp if fit_importance is None else fit_importance
    one=make(w,1,iters,fit_imp,loss_p) if method!='weight_l2' else None
    two=make(w,2,iters,fit_imp,loss_p) if method in ('gain','relative_gain') else None
    for lo in range(0,n,chunk):
        hi=min(lo+chunk,n);z=w[lo:hi].float();norm+=z.square().sum(0)
        if one is not None:
            r=(z-decode_rows(one,lo,hi)).square().sum(0);e+=r
            if two is not None:gain+=r-(z-decode_rows(two,lo,hi)).square().sum(0)
    return {'weight_l2':norm*imp,'residual':e*imp,'gain':gain*imp,'relative_gain':gain/norm.clamp_min(1e-20)}[method]


def select(score,fraction):
    k=score.numel();n2=round(k*fraction/32)*32
    if not 0<n2<k or k%32 or not torch.isfinite(score).all():raise ValueError('invalid fraction/score')
    return score.argsort(descending=True,stable=True)[:n2].sort().values


METHODS=('residual','gain','relative_gain','weight_l2','uniform')
