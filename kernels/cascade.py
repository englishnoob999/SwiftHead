import triton
import triton.language as tl

@triton.jit
def int8_pairs(X,W,S,IDS,ORDER,OUT,H:tl.constexpr,C:tl.constexpr,N:tl.constexpr,B:tl.constexpr,SORTED:tl.constexpr):
    p=tl.program_id(0)
    token=tl.load(IDS+p).to(tl.int64)
    if SORTED:
        dst=tl.load(ORDER+p).to(tl.int64)
    else:
        dst=p.to(tl.int64)
    d=tl.arange(0,B)
    a=tl.load(X+(dst//C)*H+d,d<H,other=0).to(tl.float32)
    ok=(token>=0)&(token<N)
    b=tl.load(W+token*H+d,(d<H)&ok,other=0).to(tl.float32)
    s=tl.load(S+token,ok,other=0)
    v=tl.sum(a*b,axis=0)*s
    tl.store(OUT+dst,tl.where(ok,v,float('-inf')))
