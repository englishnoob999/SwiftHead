"""Research-only INT8 intermediate reranker; original FP16 is always used last.
The symmetric per-token weight scale is fit offline. No guarantee of candidate
containment. Fixed shapes, no host reads during CUDA graph replay.
"""
import torch

@torch.inference_mode()
def quantize_rows(w,chunk=2048):
    if w.ndim!=2 or min(w.shape)<1 or chunk<1:raise ValueError('invalid weight geometry')
    q=torch.empty(w.shape,dtype=torch.int8,device=w.device)
    scale=torch.empty(w.shape[0],dtype=torch.float32,device=w.device)
    for lo in range(0,len(w),chunk):
        z=w[lo:lo+chunk].float()
        s=z.abs().amax(1)/127
        s=torch.where(s>0,s,torch.ones_like(s))
        q[lo:lo+chunk].copy_((z/s[:,None]).round().clamp(-127,127).to(torch.int8))
        scale[lo:lo+chunk].copy_(s)
    return q,scale


def rerank_scores(x,q,scale,ids,*,sorted_jobs=True):
    m,c=ids.shape;h=x.shape[1]
    if len(x)!=m or q.shape[1]!=h or scale.shape!=(len(q),):raise ValueError('invalid rerank geometry')
    x=x.contiguous();ids=ids.contiguous()
    if not x.is_cuda:
        return (x[:,None].float()*q[ids.long()].float()).sum(-1)*scale[ids.long()]
    import triton
    from .kernels.cascade import int8_pairs
    flat=ids.view(-1).to(torch.int32)
    if sorted_jobs:tokens,order=flat.sort()
    else:tokens,order=flat,flat # order unused in unsorted specialization
    out=torch.empty((m,c),device=x.device,dtype=torch.float32)
    int8_pairs[(m*c,)](x,q,scale,tokens,order,out,h,c,len(q),triton.next_power_of_2(h),sorted_jobs,num_warps=4)
    return out


def narrow(x,q,scale,ids,k,*,sorted_jobs=True):
    if not 0<k<=ids.shape[1]:raise ValueError('invalid final budget')
    if k==ids.shape[1]:return ids
    score=rerank_scores(x,q,scale,ids,sorted_jobs=sorted_jobs)
    return ids.gather(1,score.topk(k,dim=1,sorted=False).indices).contiguous()
