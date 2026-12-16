"""Two small kernels for compact standard greedy verification."""
import triton as tr
import triton.language as tl


@tr.jit
def shortlist_argmax(V, I, Out, C:tl.constexpr, VS:tl.constexpr,
                      IS:tl.constexpr, B:tl.constexpr):
    r=tl.program_id(0)
    j=tl.arange(0,B)
    v=tl.load(V+r*VS+j,j<C,other=-float('inf')).to(tl.float32)
    i=tl.load(I+r*IS+j,j<C,other=2147483647).to(tl.int32)
    # Ignore NaNs; valid finite logits are the supported runtime contract.
    v=tl.where(v==v,v,-float('inf'))
    best=tl.max(v,0)
    winner=tl.min(tl.where((j<C)&(v==best),i,2147483647),0)
    # Dense omitted scores are -inf: all -inf -> global token zero.
    tl.store(Out+r,tl.where(best==-float('inf'),0,winner))


@tr.jit
def accept_prefix(Winners,Drafts,Offsets,Sampled,Counts,
                  S:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    lo=tl.load(Offsets+r).to(tl.int64)
    hi=tl.load(Offsets+r+1).to(tl.int64)
    n=hi-lo
    j=tl.arange(0,B)
    target=tl.load(Winners+lo+j,j<n,other=-1).to(tl.int64)
    draft=tl.load(Drafts+lo+j+1,j<n-1,other=-1).to(tl.int64)
    bad=(j<n-1)&((draft<0)|(draft!=target))
    first=tl.min(tl.where(bad,j,n-1),0)
    count=first+1
    tl.store(Sampled+r*S+j,tl.where(j<count,target,-1),j<S)
    tl.store(Counts+r,count)
