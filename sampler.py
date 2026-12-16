"""Compact candidate sampler, inspired by v120's per-row compact ABI.
Sampling is approximate with respect to the original vocabulary: omitted IDs have
zero probability. No vLLM dependency or same-seed native equivalence claim.
"""
import math
import torch


def _check(values,ids,top_k,top_p,temperature,uniform):
    if values.ndim!=2 or values.shape!=ids.shape or min(values.shape)<1 or values.dtype!=torch.float16 or ids.dtype not in (torch.int32,torch.int64) or values.device!=ids.device:raise ValueError('expected FP16 values and integer IDs [M,C] on same device')
    if not isinstance(top_k,int) or not 0<=top_k<=values.shape[1] or not math.isfinite(temperature) or temperature<0 or not 0<top_p<=1:raise ValueError('invalid sampling parameters')
    if uniform is not None and (uniform.shape!=(len(values),) or uniform.dtype!=torch.float32 or uniform.device!=values.device):raise ValueError('uniform must be FP32 [M] on same device')


def reference_sample(values,ids,*,top_k=20,top_p=.95,temperature=.6,uniform=None):
    """Torch reference. Inputs must be finite, unique nonnegative IDs per row.
    A supplied uniform must be in [0,1). Equal scores prefer lower token IDs.
    """
    _check(values,ids,top_k,top_p,temperature,uniform)
    order=ids.argsort(dim=1,stable=True);v=values.gather(1,order).float();i=ids.gather(1,order)
    v,order=v.sort(dim=1,descending=True,stable=True);i=i.gather(1,order)
    k=top_k or v.shape[1];v=v[:,:k];i=i[:,:k]
    if temperature==0 or k==1:return i[:,0].long()
    e=((v-v[:,:1])/temperature).exp();prefix=e.cumsum(1)
    keep=(prefix-e<e.sum(1,keepdim=True)*top_p) if top_p<1 else torch.ones_like(e,dtype=torch.bool)
    e=e.masked_fill(~keep,0);cdf=e.cumsum(1)
    if uniform is None:uniform=torch.rand(len(v),device=v.device,dtype=torch.float32)
    eligible=e>0;positions=torch.arange(k,device=v.device)[None,:]
    winner=torch.where(eligible&(cdf>uniform[:,None]*e.sum(1,keepdim=True)),positions,k).amin(1)
    last=torch.where(eligible,positions,0).amax(1);winner=torch.where(winner<k,winner,last)
    return i.gather(1,winner[:,None]).squeeze(1).long()


def sample_candidates(values,ids,*,top_k=20,top_p=.95,temperature=.6,uniform=None):
    """Sample from compact scores. GPU fast path: one fused Triton CTA per row.
    Large lists use compact torch.topk first (boundary ties backend-dependent),
    or Torch fallback for unbounded top-k. No full-vocab materialization.
    The caller guarantees finite scores and unique nonnegative token IDs < 2**31.
    """
    _check(values,ids,top_k,top_p,temperature,uniform)
    if uniform is None:uniform=torch.rand(len(values),device=values.device,dtype=torch.float32)
    if values.is_cuda and values.shape[1]>4096 and 0<top_k<=4096:
        values,j=values.topk(top_k,dim=1,sorted=False);ids=ids.gather(1,j)
    if not values.is_cuda or values.shape[1]>4096:
        return reference_sample(values,ids,top_k=top_k,top_p=top_p,temperature=temperature,uniform=uniform)
    import triton
    from .kernels.sampler import compact_sample
    values=values.contiguous();ids=ids.contiguous();uniform=uniform.contiguous();m,c=values.shape
    out=torch.empty(m,device=values.device,dtype=torch.int64)
    compact_sample[(m,)](values,ids,uniform,out,c,top_k or c,top_p,temperature,triton.next_power_of_2(c),num_warps=4 if c<=1024 else 8,enable_fp_fusion=False)
    return out


def sample_dense(logits,*,top_k=20,top_p=.95,temperature=.6,uniform=None):
    """Strong matched baseline: dense projection then top-k + same sampler."""
    if top_k:
        values,ids=logits.topk(top_k,dim=1,sorted=False)
    else:
        values=logits;ids=torch.arange(logits.shape[1],device=logits.device).expand(len(logits),-1)
    return sample_candidates(values,ids,top_k=top_k,top_p=top_p,temperature=temperature,uniform=uniform)
