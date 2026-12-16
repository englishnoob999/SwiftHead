import triton as tr
import triton.language as tl
@tr.jit
def flash_sparse(X,W,P,Y,D:tl.constexpr,S:tl.constexpr,NP:tl.constexpr,B:tl.constexpr,BD:tl.constexpr):
    m=tl.program_id(0);p=tl.program_id(1);j=tl.program_id(2)*B+tl.arange(0,B);k=tl.arange(0,BD)
    c=tl.load(P+m*NP+p).to(tl.int64);r=c*S+j
    a=tl.load(X+m*D+k,k<D,0).to(tl.float32)
    w=tl.load(W+r[:,None]*D+k[None,:],(j[:,None]<S)&(k[None,:]<D),0).to(tl.float32)
    z=tl.sum(a[None,:]*w,1)
    tl.store(Y+m*NP*S+p*S+j,z,j<S)

