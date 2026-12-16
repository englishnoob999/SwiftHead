import torch
from .groupwise_quant import encode,unpack

class GroupwiseHead(torch.nn.Module):
    def __init__(self,w,vocab,bits=2,group=128,route='auto',tile=8,bm=16,bn=32,bk=128,cutoff=4,small_route='gemv'):
        super().__init__();self.n,self.k=w.shape;self.vocab=int(vocab);self.bits=bits;self.group=group;self.route=route;self.tile=tile;self.bm=bm;self.bn=bn;self.bk=bk;self.cutoff=cutoff;self.small_route=small_route
        if w.dtype!=torch.float16 or not w.is_contiguous() or not 0<self.vocab<=self.n or route not in ('auto','gemv','gemv_group','gemm') or small_route not in ('gemv','gemv_group') or tile not in (2,4,8,16) or bm not in (16,32,64) or bn not in (16,32,64) or bk not in (32,64,128) or cutoff<0:raise ValueError('invalid head')
        q,s=encode(w,bits,group);self.register_buffer('packed',q);self.register_buffer('scales',s);self.register_buffer('fp16',w.detach(),persistent=False)
    def coarse(self,x,route=None):
        x=x.reshape(-1,self.k).contiguous();m=len(x);route=route or self.route
        if x.dtype!=torch.float16 or x.device!=self.packed.device or m<1:raise ValueError('requires nonempty FP16 input on weight device')
        if not x.is_cuda:return torch.nn.functional.linear(x,unpack(self.packed,self.scales,self.bits,self.group))
        import triton
        from .kernels.groupwise import gemv,gemv_group,gemm
        y=torch.empty((m,self.n),device=x.device,dtype=x.dtype)
        if route=='auto':route=self.small_route if m<=self.cutoff else 'gemm'
        if route=='gemv':
            gemv[(triton.cdiv(self.n,self.tile),m)](x,self.packed,self.scales,y,self.n,self.k,self.bits,self.group,self.tile,triton.next_power_of_2(self.k//(8//self.bits)),num_warps=8 if self.tile>=8 else 4)
        elif route=='gemv_group':
            gemv_group[(triton.cdiv(self.n,self.tile),m)](x,self.packed,self.scales,y,self.n,self.k,self.bits,self.group,self.tile,triton.next_power_of_2(self.k//self.group),self.group//(8//self.bits),num_warps=8 if self.tile>=8 else 4)
        elif route=='gemm':
            gemm[(triton.cdiv(m,self.bm),triton.cdiv(self.n,self.bn))](x,self.packed,self.scales,y,m,self.n,self.k,self.bits,self.group,self.bm,self.bn,self.bk,num_warps=4,num_stages=2)
        else:raise ValueError('invalid route')
        return y
    def forward(self,x,topk=512,mode='truncated',route=None,selector='individual'):
        from .selection import candidate_ids,from_ids
        x=x.reshape(-1,self.k).contiguous();q=self.coarse(x,route)
        if not topk:return q
        if not 0<topk<=self.vocab or mode not in ('dense','truncated'):raise ValueError('invalid correction settings')
        ids=candidate_ids(q,topk,self.vocab,selector);y=q if mode=='dense' else torch.full_like(q,-torch.inf)
        return from_ids(x,y,self.fp16,ids,selector)
