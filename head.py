"""Approximate LM head: packed projection and fixed-budget FP16 correction."""
import torch
from .quantization import make, scores, select, bit_partition, DEFAULT_BITS, DEFAULT_CANDIDATES
from .kernels.layout import pack_head
MMA_ROUTES=('mma_fp16','mma_fp16_direct')
def a8_reference(x):
    z=x.reshape(*x.shape[:-1],-1,32);s=(z.abs().amax(-1,keepdim=True)/127).clamp_min(1e-12)
    return ((z/s+.5).floor().clamp(-127,127)*s).reshape_as(x)


class SwiftHead(torch.nn.Module):
    """Construct on the target device; FP16 weight is retained for rescoring.

    Fractional widths use the original data-free residual-ranked mixed partition.
    Integer 1/2/3-bit modes use a single dual-axis fit.
    """
    @torch.no_grad()
    def __init__(self,w,bits=DEFAULT_BITS,*,iters=6,method='residual',fraction=None,importance=None,allocation_importance=None,loss_p=2):
        super().__init__()
        if w.ndim!=2 or w.dtype!=torch.float16 or not w.is_contiguous() or w.shape[1]%32 or min(w.shape)<1 or iters<1:raise ValueError('contiguous FP16 [N,K], K aligned 32 required')
        self.n,self.k=w.shape;self.rotation=0;self.rank=0;self.g=1
        device=w.device;allk=torch.arange(self.k,device=device);imp=torch.ones(self.k,device=device) if importance is None else importance.to(device=device,dtype=torch.float32)
        if imp.shape!=(self.k,) or not torch.isfinite(imp).all() or (imp<=0).any():raise ValueError("invalid importance")
        alloc=imp if allocation_importance is None else allocation_importance.to(device=device,dtype=torch.float32)
        if loss_p not in (2,3,4):raise ValueError("invalid loss_p")
        ks,bs=bit_partition(self.k,bits)
        if len(bs)==2:
            expected_fraction=bits-1
            if fraction is not None and fraction!=expected_fraction:
                raise ValueError(f'fraction must be {expected_fraction} for {bits:g}-bit')
            idx2=select(scores(w,method,iters,importance=alloc,fit_importance=imp,loss_p=loss_p),expected_fraction)
            mask=torch.ones(self.k,device=device,dtype=torch.bool);mask[idx2]=False
            inds=[allk[mask],idx2];self.spec=f'mixed:{expected_fraction}'
        else:
            if fraction is not None:raise ValueError('fraction only applies to mixed bit widths')
            inds=[allk];self.spec=f'dual{int(bits)}'
        self.ks=tuple(len(i) for i in inds);self.bs=bs;self.kt=self.k;self.nb=sum(k*b//8 for k,b in zip(self.ks,bs));self.np=(self.n+31)//32*32;self.group_sizes=[self.n]
        p=torch.zeros(self.np,self.nb,dtype=torch.uint8,device=device);a=torch.zeros(self.np,2,dtype=torch.float16,device=device);beta=torch.empty(1,self.k,dtype=torch.float16,device=device)
        pb=pk=0
        for j,(idx,b) in enumerate(zip(inds,bs)):
            h=make(w.index_select(1,idx).contiguous() if len(inds)>1 else w,b,iters,imp[idx],loss_p);k=len(idx);sz=b*k//8
            p[:self.n,pb:pb+sz]=h.packed.permute(1,0,2).reshape(self.n,sz);a[:self.n,j]=h.scales[:,0];beta[0,pk:pk+k]=h.beta;pb+=sz;pk+=k
        ids=torch.full((self.np,),-1,device=device,dtype=torch.int32);ids[:self.n]=torch.arange(self.n,device=device,dtype=torch.int32)
        for key,val in dict(packed=p,scales=a,beta=beta,mapping=ids,rowgroup=torch.zeros(self.np//32,device=device,dtype=torch.int32),indices=torch.cat(inds).int().contiguous()).items():self.register_buffer(key,val,persistent=False)
        self.register_buffer('fp16',w.detach(),persistent=False)
        self.prepare_mma()
    @property
    def weight_bits(self):return sum(k*b for k,b in zip(self.ks,self.bs))/self.k
    def rotated(self,x,reference=False):return x
    @torch.no_grad()
    def prepare_mma(self):
        if max(self.bs)>3:raise ValueError('MMA supports 1/2/3-bit partitions only')
        if not hasattr(self,'packed_mma'):self.register_buffer('packed_mma',pack_head(self),persistent=False)
        return self
    def forward(self,x,candidates=DEFAULT_CANDIDATES,*,route='auto',warps=4,rp=1,tile=32,selector='individual',refiner='warp4',tail='approximate'):
        return self.project(x,candidates,route=route,warps=warps,rp=rp,tile=tile,selector=selector,refiner=refiner,tail=tail)[0]
    def project(self,x,candidates,*,route='auto',warps=4,rp=1,tile=32,selector='individual',refiner='warp4',tail='approximate'):
        from .selection import candidate_ids,from_ids
        if x.ndim!=2 or x.shape[1]!=self.k or x.dtype!=torch.float16 or x.device!=self.fp16.device or len(x)<1:raise ValueError('invalid input')
        if not 0<candidates<=self.n or tail not in ('approximate','truncated'):raise ValueError('invalid candidate budget/tail')
        x=x.contiguous();q=self.coarse(x,route,warps,rp,tile);ids=candidate_ids(q,candidates,self.n,selector)
        if tail=='truncated':q=torch.full_like(q,-torch.inf)
        if refiner in ('warp4','warp8') and x.is_cuda:
            from .kernels.warp import extension
            y=extension().refine(x,self.fp16,ids,q,int(refiner[-1]))
        elif refiner in ('warp4','warp8','tiled','individual'):y=from_ids(x,q,self.fp16,ids,'tiled' if refiner=='tiled' else 'individual')
        else:
            from .refinement import EXPERIMENTAL_REFINERS
            from .selection import compact_rescore
            if refiner not in EXPERIMENTAL_REFINERS:raise ValueError(refiner)
            y=q.scatter_(1,ids.long(),compact_rescore(x,self.fp16,ids,refiner))
        return y,ids
    def candidates(self,x,candidates=DEFAULT_CANDIDATES,*,route='auto',warps=4,rp=1,tile=32,selector='individual',refiner='warp4'):
        """Coarse search -> compact FP16 values and token IDs, no dense rescore."""
        from .selection import candidate_ids,compact_rescore
        if x.ndim!=2 or x.shape[1]!=self.k or x.dtype!=torch.float16 or x.device!=self.fp16.device or len(x)<1:raise ValueError('invalid input')
        if not 0<candidates<=self.n:raise ValueError('invalid candidate budget')
        x=x.contiguous();ids=candidate_ids(self.coarse(x,route,warps,rp,tile),candidates,self.n,selector)
        return compact_rescore(x,self.fp16,ids,refiner),ids
    def sample(self,x,candidates=DEFAULT_CANDIDATES,*,top_k=20,top_p=.95,temperature=.6,uniform=None,**config):
        """Primary speed-first path: output token IDs, not vocabulary logits."""
        from .sampler import sample_candidates
        if top_k>candidates:raise ValueError('sampling top_k exceeds candidate budget')
        values,ids=self.candidates(x,candidates,**config)
        return sample_candidates(values,ids,top_k=top_k,top_p=top_p,temperature=temperature,uniform=uniform)
    def reference(self,x,pop=False):
        # Chunked reference for tests; dequantization is NEVER included in speed runs.
        x=self.rotated(x,True);y=torch.empty(len(x),self.n,device=x.device,dtype=torch.float32)
        offset=0
        for g,size in enumerate(self.group_sizes):
            a=self.scales[offset:offset+size];p=self.packed[offset:offset+size];r=torch.zeros(len(x),size,device=x.device)
            pk=pb=0
            for j,(k,b) in enumerate(zip(self.ks,self.bs)):
                z=x.index_select(1,self.indices[pk:pk+k].long()).float()*self.beta[g,pk:pk+k].float()
                if pop:z=a8_reference(z)
                for lo in range(0,size,2048):
                    hi=min(lo+2048,size);code=p[lo:hi,pb:pb+b*k//8].reshape(hi-lo,b,k//8)
                    q=sum((torch.stack([(code[:,i]>>s)&1 for s in range(8)],-1).reshape(hi-lo,k).float()*2-1)*(1<<i) for i in range(b))
                    r[:,lo:hi]+=(z@q.T)*a[lo:hi,j].float()
                pk+=k;pb+=b*k//8
            y[:,self.mapping[offset:offset+size].long()]=r;offset+=(size+31)//32*32
        return y.half()

    def _coarse_base(self,x,route='warp_shared',warps=8,rp=2,tile=4):
        if x.dtype!=torch.float16 or x.ndim!=2 or x.shape[1]!=self.k:raise ValueError('FP16 X shape')
        if not x.is_cuda:return self.reference(x,route.startswith('pop'))
        import triton
        from .kernels.lut import lut4,fused,pack_a8
        x=x.contiguous();x=self.rotated(x);m=len(x);pop=route.startswith('pop')
        if route not in ('triton','warp_shared','warp_global','pop_shared','pop_global','pop_multi2','pop_multi4','pop_reuse_shared','pop_reuse_global'):raise ValueError(route)
        if pop:
            l=torch.empty((m,self.g,self.kt//32*10),device=x.device,dtype=torch.int32)
            pack_a8[(m,self.g,triton.cdiv(self.kt//32,8))](x,self.indices,self.beta,l,self.k,self.kt,self.g,8,num_warps=4)
        else:
            l=torch.empty((m,self.g,self.kt*2),device=x.device,dtype=torch.float32)
            lut4[(m,self.g,triton.cdiv(self.kt//4,32))](x,self.indices,self.beta,l,self.k,self.kt,self.g,32,num_warps=4)
        k0=self.ks[0];k1=self.ks[1] if len(self.ks)>1 else 0;b0=self.bs[0];b1=self.bs[1] if len(self.bs)>1 else 0
        if route=='triton':
            y=torch.empty((m,self.n),device=x.device,dtype=x.dtype)
            fused[(triton.cdiv(self.np,tile),m)](self.packed,self.scales,l,self.mapping,self.rowgroup,y,self.n,self.np,self.nb,self.kt,self.g,k0,k1,b0,b1,tile,triton.next_power_of_2(max(self.ks)//8),num_warps=warps)
        else:
            from .kernels.warp import extension
            mt=int(route[-1]) if route.startswith('pop_multi') else 1
            y=extension(max(self.bs)).forward(self.packed,self.scales,l,self.mapping,self.rowgroup,self.n,k0,k1,b0,b1,warps,rp,route.endswith('shared') or mt>1,pop,mt,route.startswith('pop_reuse_'))
        return y

    def tc_reference(self,x,route):
        x=self.rotated(x,True)
        out=torch.empty((len(x),self.n),device=x.device,dtype=torch.float32);off=0
        for g,size in enumerate(self.group_sizes):
            a=self.scales[off:off+size];p=self.packed[off:off+size];r=torch.zeros_like(out[:,:size]);pk=pb=0
            for j,(k,b) in enumerate(zip(self.ks,self.bs)):
                z=x.index_select(1,self.indices[pk:pk+k].long()).float()*self.beta[g,pk:pk+k].float()
                z=z.half().float()
                for lo in range(0,size,2048):
                    hi=min(size,lo+2048);code=p[lo:hi,pb:pb+b*k//8].reshape(hi-lo,b,k//8)
                    q=sum((torch.stack([(code[:,i]>>s)&1 for s in range(8)],-1).reshape(hi-lo,k).float()*2-1)*(1<<i) for i in range(b))
                    r[:,lo:hi]+=(z@q.T)*a[lo:hi,j].float()
                pk+=k;pb+=b*k//8
            out[:,self.mapping[off:off+size].long()]=r;off+=(size+31)//32*32
        return out.half()

    def coarse(self,x,route='auto',warps=4,rp=1,tile=32):
        if route=='auto':
            if len(x)<=2:
                route='pop_shared' if self.k//32*40<=48*1024 else 'pop_global'
            else:
                route='mma_fp16';tile=64 if len(x)<16 else 128
                # Ensure auto tile remains legal for either supported warp count.
                tile=max(tile,warps*8)
        if route in MMA_ROUTES and max(self.bs)>3:raise ValueError('MMA supports 1/2/3-bit partitions only')
        if route not in MMA_ROUTES:return self._coarse_base(x,route,warps,rp,tile)
        if x.dtype!=torch.float16 or x.ndim!=2 or x.shape[1]!=self.k:raise ValueError('FP16 X shape')
        if not x.is_cuda:return self.tc_reference(x,route)
        if not hasattr(self,'packed_mma'):raise RuntimeError('prepare_mma() required')
        nw=tile//(warps*8)
        if warps not in (4,8) or tile!=nw*warps*8 or nw not in (1,2,4) or rp not in (1,2,4,8) or nw*rp>16:raise ValueError('MMA tile')
        # Each N tile starts on an N8 boundary, row groups aligned32.
        orig=x.contiguous();x=self.rotated(orig);m=len(x);mp=(m+15)//16*16
        k0=self.ks[0];k1=self.ks[1] if len(self.ks)>1 else 0;b0=self.bs[0];b1=self.bs[1] if len(self.bs)>1 else 0
        p0=(k0+127)//128*128;p1=(k1+127)//128*128;kp=p0+p1
        packed=route=='mma_fp16'
        from .kernels.activation import activation
        from .kernels.mma import extension
        if packed:
            z=torch.empty((self.g,mp//16,kp//16,32,4),device=x.device,dtype=torch.int32)
            activation[(mp//16,(kp*8+511)//512,self.g)](x,self.indices,self.beta,z,self.k,self.kt,m,mp,k0,k1,p0,p1,True,num_warps=4)
        else:
            z=torch.empty((self.g,mp,kp),device=x.device,dtype=torch.float16)
            activation[(mp,(kp+511)//512,self.g)](x,self.indices,self.beta,z,self.k,self.kt,m,mp,k0,k1,p0,p1,False,num_warps=4)
        y=extension(max(self.bs)).forward(self.packed_mma,z,self.scales,self.mapping,self.rowgroup,self.n,m,p0,p1,b0,b1,warps,rp,nw,packed)
        return y
