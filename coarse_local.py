"""Experimental coarse+local candidate paths; not implicitly enabled in serving."""
import torch
from .tile_selection import merge, valid_slots


def packed_mma_local(head,x,k,*,nw=4,rp=1,local=4):
    """Existing packed MMA arithmetic + warp-local top-k epilogue.
    A local cap smaller than K is approximate. No [M,V] coarse allocation.
    """
    if not 0<k<=head.n or nw not in (1,2,4) or rp not in (1,2,4,8) or nw*rp>16 or not 0<local<=8*nw:
        raise ValueError('invalid fused geometry')
    if head.g!=1 or getattr(head,'rotation',0):raise ValueError('single unrotated group required')
    if valid_slots(head.n,8*nw,local)<k:raise ValueError('insufficient local candidates')
    if not x.is_cuda or x.dtype!=torch.float16 or x.ndim!=2 or x.shape[1]!=head.k or x.device!=head.fp16.device:
        raise ValueError('CUDA FP16 input required')
    from .kernels.activation import activation
    from .kernels.build import load_for_current_device
    x=x.contiguous();m=len(x);mp=(m+15)//16*16
    k0=head.ks[0];k1=head.ks[1] if len(head.ks)>1 else 0
    b0=head.bs[0];b1=head.bs[1] if len(head.bs)>1 else 0
    p0=(k0+127)//128*128;p1=(k1+127)//128*128;kp=p0+p1
    z=torch.empty((head.g,mp//16,kp//16,32,4),device=x.device,dtype=torch.int32)
    activation[(mp//16,(kp*8+511)//512,head.g)](x,head.indices,head.beta,z,head.k,head.kt,m,mp,k0,k1,p0,p1,True,num_warps=4)
    ext=load_for_current_device('mma_local','v1',(8,0))
    values,ids=ext.forward(head.packed_mma,z,head.scales,head.mapping,head.rowgroup,head.n,m,p0,p1,b0,b1,4,rp,nw,True,local)
    return merge(values,ids,k)


class HummingTiles:
    """Reuse Humming's native GEMM on vocabulary shards, select immediately.
    This is NOT an in-kernel Humming epilogue. Each shard is still dense.
    No full [M,V] allocation; same quantized input reused for all shards.
    """
    def __init__(self,head,width):
        from types import SimpleNamespace
        from .benchmarks.profile_humming import Projection
        if width<128 or width%128 or head.n%128 or head.g!=1 or getattr(head,'rotation',0):
            raise ValueError('Humming shards require contiguous single group and N aligned 128')
        self.n=head.n;self.width=width;self.parts=[];self.bytes=0
        for lo in range(0,head.n,width):
            hi=min(lo+width,head.n);n=hi-lo
            h=SimpleNamespace(n=n,k=head.k,g=1,group_sizes=[n],fp16=head.fp16[lo:hi],
                mapping=torch.arange(n,device=head.fp16.device,dtype=torch.int32),
                ks=head.ks,bs=head.bs,scales=head.scales[lo:hi],beta=head.beta,
                packed=head.packed[lo:hi],indices=head.indices)
            p=Projection(h,'fp8','wide');self.parts.append((lo,n,p));self.bytes+=p.bytes
    def select(self,x,k,cap):
        if not 0<k<=self.n or not 0<cap<=self.width or valid_slots(self.n,self.width,cap)<k:raise ValueError('invalid Humming local cap')
        converted=self.parts[0][2].convert(x);vv=[];ii=[]
        for lo,n,p in self.parts:
            y=p.finish(p.gemm(converted),converted)
            v,i=y.topk(min(cap,n),dim=-1,sorted=False)
            vv.append(v);ii.append(i.to(torch.int32)+lo)
            del y,i
        return merge(torch.cat(vv,dim=-1),torch.cat(ii,dim=-1),k)
