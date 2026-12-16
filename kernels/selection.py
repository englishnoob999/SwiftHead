import triton
import triton.language as tl

@triton.jit
def tiled_rescore(X,W,I,Y,K:tl.constexpr,N:tl.constexpr,T:tl.constexpr,BK:tl.constexpr,BJ:tl.constexpr,COMPACT:tl.constexpr=False):
    m=tl.program_id(0)
    j=tl.program_id(1)*BJ+tl.arange(0,BJ)
    r=tl.load(I+m*T+j,j<T,other=0).to(tl.int32)
    k=tl.arange(0,BK)
    x=tl.load(X+m*K+k,k<K,other=0).to(tl.float32)
    w=tl.load(W+r[:,None]*K+k[None,:],(j[:,None]<T)&(k[None,:]<K),other=0).to(tl.float32)
    z=tl.sum(w*x[None,:],1)
    tl.store(Y+m*T+j if COMPACT else Y+m*N+r,z,j<T)

# Exact FP16 ordering, including negative numbers; normalize signed zero.
@triton.jit
def ordered(v):
    b=v.to(tl.uint16,bitcast=True).to(tl.int32)
    b=tl.where((b&32767)==0,0,b)
    return tl.where((b&32768)!=0,65535-b,b^32768)

@triton.jit
def hist_high(Y,H,N:tl.constexpr,V:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    m=tl.program_id(0); c=tl.program_id(1)
    j=c*B+tl.arange(0,B)
    v=tl.load(Y+m*N+j,j<V,other=0)
    h=tl.histogram(tl.where(j<V,ordered(v)>>8,256),256)
    tl.store(H+(m*C+c)*256+tl.arange(0,256),h)

@triton.jit
def choose(H,R,C:tl.constexpr,BC:tl.constexpr,T:tl.constexpr,LOW:tl.constexpr):
    m=tl.program_id(0); c=tl.arange(0,BC); b=tl.arange(0,256)
    h=tl.load(H+(m*C+c[:,None])*256+b[None,:],c[:,None]<C,other=0)
    counts=tl.sum(h,0)
    rank=T
    if LOW: rank=tl.load(R+m*3+1)
    above=tl.sum(counts,0)-tl.cumsum(counts,0)
    bucket=tl.max(tl.where((above<rank)&(above+counts>=rank),b,-1),0)
    remaining=rank-tl.sum(tl.where(b>bucket,counts,0),0)
    if LOW:
        high=tl.load(R+m*3)
        tl.store(R+m*3+2,high*256+bucket)
        tl.store(R+m*3+1,remaining)
    else:
        tl.store(R+m*3,bucket)
        tl.store(R+m*3+1,remaining)

@triton.jit
def hist_low(Y,H,R,N:tl.constexpr,V:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    m=tl.program_id(0); c=tl.program_id(1); j=c*B+tl.arange(0,B)
    v=tl.load(Y+m*N+j,j<V,other=0); a=ordered(v)
    high=tl.load(R+m*3)
    h=tl.histogram(tl.where((j<V)&((a>>8)==high),a&255,256),256)
    tl.store(H+(m*C+c)*256+tl.arange(0,256),h)

@triton.jit
def count(Y,R,P,N:tl.constexpr,V:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    m=tl.program_id(0); c=tl.program_id(1); j=c*B+tl.arange(0,B)
    a=ordered(tl.load(Y+m*N+j,j<V,other=0)); r=tl.load(R+m*3+2)
    tl.store(P+(m*C+c)*2,tl.sum(((j<V)&(a>r)).to(tl.int32),0))
    tl.store(P+(m*C+c)*2+1,tl.sum(((j<V)&(a==r)).to(tl.int32),0))

@triton.jit
def compact(Y,R,P,I,N:tl.constexpr,V:tl.constexpr,C:tl.constexpr,BC:tl.constexpr,B:tl.constexpr,T:tl.constexpr):
    m=tl.program_id(0); c=tl.program_id(1); j=c*B+tl.arange(0,B)
    blocks=tl.arange(0,BC)
    gt=tl.load(P+(m*C+blocks)*2,blocks<C,other=0)
    eq=tl.load(P+(m*C+blocks)*2+1,blocks<C,other=0)
    a=ordered(tl.load(Y+m*N+j,j<V,other=0)); r=tl.load(R+m*3+2)
    g=(j<V)&(a>r); e=(j<V)&(a==r)
    gp=tl.sum(tl.where(blocks<c,gt,0),0)+tl.cumsum(g.to(tl.int32),0)-1
    ep=tl.sum(gt,0)+tl.sum(tl.where(blocks<c,eq,0),0)+tl.cumsum(e.to(tl.int32),0)-1
    tl.store(I+m*T+gp,j,g&(gp<T))
    tl.store(I+m*T+ep,j,e&(ep<T))
