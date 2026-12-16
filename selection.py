"""Exact FP16 radix selection and tiled rescoring. Finite logits required for radix."""
import torch
METHODS=('tiled','radix','radix4','flash','flash4')


def resolve_selector(method, device, *, head_graph=False):
    """Resolve automatic routing on the actual worker device, before decode.

    SM12x is conservatively excluded based on the reported SM120 failure.
    This is a local policy, not a FlashInfer support matrix. Explicit selectors
    are not silently rewritten. Never catch CUDA execution errors and retry.
    """
    if method != 'auto':
        return method
    device = torch.device(device)
    if device.type != 'cuda' or head_graph:
        return 'individual'
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8 or major == 12:
        return 'individual'
    try:
        from flashinfer import top_k
    except (ImportError, OSError):
        return 'individual'
    return 'flash' if callable(top_k) else 'individual'


def candidate_ids(logits,topk,vocab,method):
    t=min(topk,vocab)
    if method == 'auto':
        method = resolve_selector(method, logits.device)
    if method in ('tune','tune-local'):
        # Untuned eager/uncaptured shape uses safe baseline. Hybrid prewarm
        # resolves these to concrete selectors before capture.
        method='individual'
    if method.startswith('local'):
        from .tile_selection import local_geometry,tile_candidates
        return tile_candidates(logits,t,vocab,*local_geometry(method))
    if method in ('flashgraph8192','flashgraph4096'):
        from .tile_selection import flashgraph_shard_ids
        return flashgraph_shard_ids(logits,t,vocab,int(method.removeprefix('flashgraph')))
    if method=='flashgraph':
        from .tile_selection import flashgraph_ids
        return flashgraph_ids(logits,t,vocab)
    if method.startswith('flash'):
        from flashinfer import top_k
        # API explicitly returns (values, indices); fail loudly if unavailable.
        values,ids=top_k(logits[:,:vocab].contiguous(),t)
        return ids.contiguous()
    if not method.startswith('radix') or not logits.is_cuda:
        return logits[:,:vocab].topk(t,dim=-1,sorted=False).indices.contiguous()
    import triton
    from .kernels import selection as k
    if logits.dtype!=torch.float16 or not logits.is_contiguous():raise ValueError('radix requires contiguous FP16')
    m,n=logits.shape;b=2048;c=triton.cdiv(vocab,b);bc=triton.next_power_of_2(c)
    hist=torch.empty((m,c,256),device=logits.device,dtype=torch.int32)
    rank=torch.empty((m,3),device=logits.device,dtype=torch.int32)
    counts=torch.empty((m,c,2),device=logits.device,dtype=torch.int32)
    ids=torch.empty((m,t),device=logits.device,dtype=torch.int32)
    k.hist_high[(m,c)](logits,hist,n,vocab,c,b,num_warps=8)
    k.choose[(m,)](hist,rank,c,bc,t,False,num_warps=8)
    k.hist_low[(m,c)](logits,hist,rank,n,vocab,c,b,num_warps=8)
    k.choose[(m,)](hist,rank,c,bc,t,True,num_warps=8)
    k.count[(m,c)](logits,rank,counts,n,vocab,c,b,num_warps=4)
    k.compact[(m,c)](logits,rank,counts,ids,n,vocab,c,bc,b,t,num_warps=4)
    return ids

def from_ids(x,logits,w,ids,method):
    if not x.is_cuda:
        for i in range(len(x)):
            r=ids[i].long();logits[i,r]=(x[i:i+1]@w[r].T)[0]
        return logits
    import triton
    from .kernels.selection import tiled_rescore
    from .kernels.rescore import rescore_candidates
    m,k=x.shape;t=ids.shape[1];n=logits.shape[1];bk=triton.next_power_of_2(k)
    if method in ('radix','flash','individual'):
        rescore_candidates[(m,t)](x,w,ids,logits,k,n,t,bk,num_warps=8)
    else:
        bj=4
        tiled_rescore[(m,triton.cdiv(t,bj))](x,w,ids,logits,k,n,t,bk,bj,num_warps=8)
    return logits

def rescore(x,logits,w,topk,vocab,method):
    if not topk:return logits
    return from_ids(x,logits,w,candidate_ids(logits,topk,vocab,method),method)


def compact_rescore(x,w,ids,method='warp4'):
    """Return [M,C] FP16 values in candidate-ID order; no dense scatter/gather."""
    from .refinement import REFINERS, EXPERIMENTAL_REFINERS, experimental_rescore
    if method not in REFINERS:raise ValueError(method)
    if method in EXPERIMENTAL_REFINERS:return experimental_rescore(x,w,ids,method)
    x=x.contiguous();ids=ids.contiguous();m,k=x.shape;t=ids.shape[1];n=w.shape[0]
    if not x.is_cuda:
        return torch.stack([(x[i:i+1]@w[ids[i].long()].T)[0] for i in range(m)])
    if method.startswith('warp'):
        from .kernels.warp import extension
        return extension().refine_compact(x,w,ids,int(method[-1]))
    import triton
    out=torch.empty((m,t),device=x.device,dtype=torch.float16);bk=triton.next_power_of_2(k)
    if method=='individual':
        from .kernels.rescore import rescore_candidates
        rescore_candidates[(m,t)](x,w,ids,out,k,n,t,bk,True,num_warps=8)
    else:
        from .kernels.selection import tiled_rescore
        tiled_rescore[(m,triton.cdiv(t,4))](x,w,ids,out,k,n,t,bk,4,True,num_warps=8)
    return out
