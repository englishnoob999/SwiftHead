import triton
import triton.language as tl

@triton.jit
def gemv(X,Q,S,Y,N:tl.constexpr,K:tl.constexpr,BITS:tl.constexpr,G:tl.constexpr,BN:tl.constexpr,BP:tl.constexpr):
    m=tl.program_id(1);n=tl.program_id(0)*BN+tl.arange(0,BN);p=tl.arange(0,BP)
    P:tl.constexpr=8//BITS
    q=tl.load(Q+n[:,None]*(K//P)+p[None,:],(n[:,None]<N)&(p[None,:]<K//P),other=0).to(tl.uint32)
    s=tl.load(S+n[:,None]*(K//G)+p[None,:]//(G//P),(n[:,None]<N)&(p[None,:]<K//P),other=0).to(tl.float32)
    acc=tl.full((BN,BP),0,tl.float32)
    for i in tl.static_range(P):
        a=tl.load(X+m*K+p*P+i,p*P+i<K,other=0).to(tl.float32)
        v=(((q>>(i*BITS))&((1<<BITS)-1)).to(tl.float32)*2-((1<<BITS)-1))*s
        acc+=v.to(tl.float16).to(tl.float32)*a[None,:]
    tl.store(Y+m*N+n,tl.sum(acc,1),n<N)

@triton.jit
def gemm(X,Q,S,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BITS:tl.constexpr,G:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    m=tl.program_id(0)*BM+tl.arange(0,BM);n=tl.program_id(1)*BN+tl.arange(0,BN);k=tl.arange(0,BK)
    P:tl.constexpr=8//BITS
    acc=tl.full((BM,BN),0,tl.float32)
    for j in range(tl.cdiv(K,BK)):
        kk=j*BK+k
        a=tl.load(X+m[:,None]*K+kk[None,:],(m[:,None]<M)&(kk[None,:]<K),other=0)
        q=tl.load(Q+n[:,None]*(K//P)+kk[None,:]//P,(n[:,None]<N)&(kk[None,:]<K),other=0).to(tl.uint32)
        s=tl.load(S+n[:,None]*(K//G)+kk[None,:]//G,(n[:,None]<N)&(kk[None,:]<K),other=0).to(tl.float32)
        b=((((q>>((kk[None,:]%P)*BITS))&((1<<BITS)-1)).to(tl.float32)*2-((1<<BITS)-1))*s).to(tl.float16)
        acc=tl.dot(a,tl.trans(b),acc)
    tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))

@triton.jit
def gemv_group(X,Q,S,Y,N:tl.constexpr,K:tl.constexpr,BITS:tl.constexpr,G:tl.constexpr,BN:tl.constexpr,BG:tl.constexpr,BP:tl.constexpr):
    # Groupwise dot products: delay scaling until after reduction. For INT2,
    # separate signed contributions of the outer levels so FP16 rounding of
    # 3*scale matches the actual dequantized FP16 weights.
    m=tl.program_id(1);n=tl.program_id(0)*BN+tl.arange(0,BN)
    g=tl.arange(0,BG);p=tl.arange(0,BP)
    P:tl.constexpr=8//BITS
    off=g[:,None]*(G//P)+p[None,:]
    valid=(g[:,None]<K//G)&(p[None,:]<G//P)
    q=tl.load(Q+n[:,None,None]*(K//P)+off[None,:,:],(n[:,None,None]<N)&valid[None,:,:],other=0).to(tl.uint32)
    inner=tl.full((BN,BG,BP),0,tl.float32)
    outer=tl.full((BN,BG,BP),0,tl.float32)
    for i in tl.static_range(P):
        a=tl.load(X+m*K+off*P+i,valid,other=0).to(tl.float32)
        code=(q>>(i*BITS))&((1<<BITS)-1)
        signed=tl.where(code >= (1<<(BITS-1)),a[None,:,:],-a[None,:,:])
        inner+=signed
        if BITS==2:
            outer+=tl.where((code==0)|(code==3),signed,0.)
    scale=tl.load(S+n[:,None]*(K//G)+g[None,:],(n[:,None]<N)&(g[None,:]<K//G),other=0).to(tl.float32)
    acc=tl.sum(inner,2)*scale
    if BITS==2:
        scale3=(scale*3).to(tl.float16).to(tl.float32)
        acc+=tl.sum(outer,2)*(scale3-scale)
    tl.store(Y+m*N+n,tl.sum(acc,1),n<N)
