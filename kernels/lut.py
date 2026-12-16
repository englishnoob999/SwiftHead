"""Fused LUT4 warp-style Triton fallback; also LUT generation and block Hadamard."""
import triton as tr
import triton.language as tl

@tr.jit
def lut4(X,I,B,L,K:tl.constexpr,KT:tl.constexpr,G:tl.constexpr,BC:tl.constexpr):
    m=tl.program_id(0);g=tl.program_id(1);p=tl.program_id(2)*BC+tl.arange(0,BC);c=tl.arange(0,8)
    s=tl.full((BC,8),0,tl.float32)
    for j in tl.static_range(4):
        ix=tl.load(I+4*p+j,p<KT//4,other=0);x=tl.load(X+m*K+ix,p<KT//4,other=0).to(tl.float32)
        b=tl.load(B+g*KT+p*4+j,p<KT//4,other=0).to(tl.float32)
        s+=x[:,None]*b[:,None]*tl.where(((c[None,:]>>j)&1)!=0,1.,-1.)
    off=(p[:,None]*8+c[None,:])^((p[:,None]//8)&31)
    tl.store(L+(m*G+g)*KT*2+off,s,p[:,None]<KT//4)

@tr.jit
def lookup(L,code,m,g,p,KT:tl.constexpr,G:tl.constexpr,mask):
    hi=code>=8;ix=tl.where(hi,15-code,code)
    off=(p*8+ix)^((p//8)&31)
    z=tl.load(L+(m*G+g)*KT*2+off,mask,other=0)
    return tl.where(hi,-z,z)

@tr.jit
def part_dot(P,A,L,n,g,p,m,NP:tl.constexpr,NB:tl.constexpr,KT:tl.constexpr,G:tl.constexpr,K:tl.constexpr,BITS:tl.constexpr,OFF:tl.constexpr,LO:tl.constexpr,PART:tl.constexpr,BN:tl.constexpr,BP:tl.constexpr):
    mask=(n[:,None]<NP)&(p[None,:]<K//8)
    acc=tl.full((BN,BP),0,tl.float32)
    for bit in tl.static_range(BITS):
        q=tl.load(P+n[:,None]*NB+OFF+bit*(K//8)+p[None,:],mask,other=0).to(tl.int32)
        a=lookup(L,q&15,m,g[:,None],LO+2*p[None,:],KT,G,mask)
        b=lookup(L,q>>4,m,g[:,None],LO+2*p[None,:]+1,KT,G,mask)
        acc+=(a+b)*(1<<bit)
    s=tl.load(A+n*2+PART,n<NP,other=0).to(tl.float32)
    return tl.sum(acc,1)*s

@tr.jit
def fused(P,A,L,MAP,GR,Y,N:tl.constexpr,NP:tl.constexpr,NB:tl.constexpr,KT:tl.constexpr,G:tl.constexpr,K0:tl.constexpr,K1:tl.constexpr,B0:tl.constexpr,B1:tl.constexpr,BN:tl.constexpr,BP:tl.constexpr):
    m=tl.program_id(1);n=tl.program_id(0)*BN+tl.arange(0,BN);g=tl.load(GR+n//32,n<NP,other=0).to(tl.int32)
    ids=tl.load(MAP+n,n<NP,other=-1);p=tl.arange(0,BP)
    total=part_dot(P,A,L,n,g,p,m,NP,NB,KT,G,K0,B0,0,0,0,BN,BP)
    if K1>0:
        total+=part_dot(P,A,L,n,g,p,m,NP,NB,KT,G,K1,B1,B0*K0//8,K0//4,1,BN,BP)
    tl.store(Y+m*N+ids,total,(n<NP)&(ids>=0))

@tr.jit
def hadamard(X,Y,K:tl.constexpr,B:tl.constexpr,LOG:tl.constexpr):
    m=tl.program_id(0);b=tl.program_id(1);i=tl.arange(0,B)
    z=tl.load(X+m*K+b*B+i).to(tl.float32)
    for j in tl.static_range(LOG):
        other=tl.gather(z,i^(1<<j),0)
        z=tl.where((i&(1<<j))==0,z+other,other-z)
    tl.store(Y+m*K+b*B+i,z*(B**-.5))

@tr.jit
def pack_a8(X,I,B,T,K:tl.constexpr,KT:tl.constexpr,G:tl.constexpr,BC:tl.constexpr):
    m=tl.program_id(0);g=tl.program_id(1);p=tl.program_id(2)*BC+tl.arange(0,BC);i=tl.arange(0,32)
    j=p[:,None]*32+i[None,:];valid=p[:,None]<KT//32
    ix=tl.load(I+j,valid,other=0);x=tl.load(X+m*K+ix,valid,other=0).to(tl.float32)
    x*=tl.load(B+g*KT+j,valid,other=0).to(tl.float32)
    scale=tl.maximum(tl.max(tl.abs(x),1)/127.,1e-12)
    q=tl.minimum(tl.maximum(tl.floor(x/scale[:,None]+.5),-127.),127.).to(tl.int32)
    dest=((m*G+g)*(KT//32)+p)*10
    for b in tl.static_range(8):
        word=tl.sum((((q>>b)&1).to(tl.uint32))<<i[None,:],1)
        tl.store(T+dest+b,word.to(tl.int32,bitcast=True),p<KT//32)
    tl.store(T+dest+8,tl.sum(q,1),p<KT//32)
    tl.store(T+dest+9,scale.to(tl.int32,bitcast=True),p<KT//32)
