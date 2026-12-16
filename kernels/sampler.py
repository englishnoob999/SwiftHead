"""Approximate compact top-k/top-p and inverse-CDF sampling, one CTA per row.
No interval arithmetic, certificate, dense scatter, or native fallback.
"""
import triton as tr
import triton.language as tl
from .selection import ordered

@tr.jit
def compact_sample(V,I,U,Out,C:tl.constexpr,K:tl.constexpr,P:tl.constexpr,T:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,B)
    v=tl.load(V+row*C+j,j<C,other=0)
    ids=tl.load(I+row*C+j,j<C,other=0).to(tl.int64)
    # Greedy does not need a sort, exponentials or a random number.
    if T==0.0 or K==1:
        valid=(j<C)&(tl.abs(v.to(tl.float32))<float('inf'))
        maximum=tl.max(tl.where(valid,v.to(tl.float32),-float('inf')),0)
        winner=tl.min(tl.where(valid&(v.to(tl.float32)==maximum),ids,0xffffffff),0)
        tl.store(Out+row,tl.where(winner<0xffffffff,winner,-1))
    else:
        # Sort FP16 logits descending, lower token ID first at ties. Zero is padding.
        key=(ordered(v).to(tl.int64)<<32)|(0xffffffff-ids)
        key=tl.sort(tl.where((j<C)&(tl.abs(v.to(tl.float32))<float('inf')),key,0),descending=True)
        ids=(0xffffffff-(key&0xffffffff)).to(tl.int64)
        code=(key>>32).to(tl.int32)
        raw=tl.where(code<32768,65535-code,code^32768).to(tl.uint16)
        z=raw.to(tl.float16,bitcast=True).to(tl.float32)
        valid=(key!=0)&(j<K)
        maximum=tl.max(tl.where(valid,z,-float('inf')),0)
        e=tl.where(valid,tl.exp((z-maximum)/T),0.)
        mass=tl.sum(e,0)
        prefix=tl.cumsum(e,0)
        keep=valid
        if P<1.0:keep=valid&((prefix-e)<P*mass)
        kept=tl.where(keep,e,0.)
        retained=tl.sum(kept,0)
        cdf=tl.cumsum(kept,0)
        u=tl.load(U+row)
        first=tl.min(tl.where(keep&(kept>0)&(cdf>u*retained),j,B),0)
        last=tl.max(tl.where(keep&(kept>0),j,0),0)
        winner=tl.where(first<B,first,last)
        token=tl.sum(tl.where(j==winner,ids,0),0)
        tl.store(Out+row,tl.where(tl.max(key,0)>0,token,-1))
