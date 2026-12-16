"""Experimental FP16 tensor-core refinement using the diagonal of pair tiles.

Each tile contains P (hidden row, vocabulary ID) pairs. Compute a P x P
cross product and keep only its diagonal. Sorting the pairs by ID improves
weight locality; duplicates are not explicitly deduplicated in this path.
FP32 accumulation order is different from warp4. Fixed-shape, graph-safe.
"""
import triton
import triton.language as tl


@triton.jit
def diagonal_dot(X, W, IDS, ORDER, Y, JOBS:tl.constexpr, K:tl.constexpr,
                 C:tl.constexpr, N:tl.constexpr, P:tl.constexpr,
                 BK:tl.constexpr, SORTED:tl.constexpr):
    p=tl.arange(0,P)
    j=tl.program_id(0)*P+p
    active=j<JOBS
    tok=tl.load(IDS+j,active,other=0).to(tl.int32)
    if SORTED:
        pos=tl.load(ORDER+j,active,other=0).to(tl.int64)
    else:
        pos=j.to(tl.int64)
    row=pos//C
    kk=tl.arange(0,BK)
    acc=tl.full((P,P),0,tl.float32)
    for b in range(triton.cdiv(K,BK)):
        k=b*BK+kk
        a=tl.load(X+row[:,None]*K+k[None,:],active[:,None] & (k[None,:]<K),other=0)
        # B is [BK,P]; K-contiguous FP16 weight rows.
        weight=tl.load(W+tok[None,:].to(tl.int64)*K+k[:,None],
                       active[None,:] & (tok[None,:]>=0) & (tok[None,:]<N) & (k[:,None]<K),other=0)
        acc=tl.dot(a,weight,acc)
    out=tl.sum(tl.where(p[:,None]==p[None,:],acc,0.),axis=1)
    out=tl.where((tok>=0)&(tok<N),out,float('nan'))
    tl.store(Y+pos,out,active)


@triton.jit
def union_scatter_unique(IDS,RANKS,UNIQUE,L:tl.constexpr,B:tl.constexpr):
    g=tl.program_id(0);i=tl.program_id(1)*B+tl.arange(0,B)
    rank=tl.load(RANKS+g*L+i,i<L,other=-1)
    prev=tl.load(RANKS+g*L+i-1,(i>0)&(i<L),other=-1)
    tok=tl.load(IDS+g*L+i,i<L,other=-1)
    tl.store(UNIQUE+g*L+rank,tok,(i<L)&(rank!=prev))


@triton.jit
def union_dot(X,W,UNIQUE,COUNTS,TMP,M:tl.constexpr,K:tl.constexpr,N:tl.constexpr,
              L:tl.constexpr,R:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    g=tl.program_id(0);tile=tl.program_id(1)*BN
    count=tl.load(COUNTS+g)
    # Launch is capacity-based, not data-dependent. Unused tiles do no work.
    if tile<count:
        row=g*R+tl.arange(0,R);j=tile+tl.arange(0,BN)
        token=tl.load(UNIQUE+g*L+j,j<count,other=-1).to(tl.int64)
        kk=tl.arange(0,BK)
        acc=tl.full((R,BN),0,tl.float32)
        for b in range(triton.cdiv(K,BK)):
            k=b*BK+kk
            a=tl.load(X+row[:,None].to(tl.int64)*K+k[None,:],(row[:,None]<M)&(k[None,:]<K),other=0)
            weight=tl.load(W+token[None,:]*K+k[:,None],(j[None,:]<count)&(token[None,:]>=0)&(token[None,:]<N)&(k[:,None]<K),other=0)
            acc=tl.dot(a,weight,acc)
        acc=tl.where((token[None,:]>=0)&(token[None,:]<N),acc,float('nan'))
        rr=tl.arange(0,R)
        tl.store(TMP+(g*R+rr[:,None]).to(tl.int64)*L+j[None,:],acc,(row[:,None]<M)&(j[None,:]<count))


@triton.jit
def union_gather(ORDER,RANKS,TMP,Y,M:tl.constexpr,C:tl.constexpr,L:tl.constexpr,R:tl.constexpr,B:tl.constexpr):
    g=tl.program_id(0);i=tl.program_id(1)*B+tl.arange(0,B)
    pos=tl.load(ORDER+g*L+i,i<L,other=0).to(tl.int64)
    rank=tl.load(RANKS+g*L+i,i<L,other=0).to(tl.int64)
    dst=g*L+pos
    v=tl.load(TMP+(g*R+pos//C)*L+rank,(i<L)&(dst<M*C),other=0)
    tl.store(Y+dst,v,(i<L)&(dst<M*C))
