import triton
import triton.language as tl

@triton.jit
def rescore_candidates(X,W,I,Y,K:tl.constexpr,N:tl.constexpr,T:tl.constexpr,BK:tl.constexpr,COMPACT:tl.constexpr=False):
    m=tl.program_id(0); j=tl.program_id(1); row=tl.load(I+m*T+j).to(tl.int32)
    k=tl.arange(0,BK)
    x=tl.load(X+m*K+k,k<K,other=0).to(tl.float32)
    w=tl.load(W+row*K+k,k<K,other=0).to(tl.float32)
    value=tl.sum(x*w,0)
    tl.store(Y+m*T+j if COMPACT else Y+m*N+row,value)

