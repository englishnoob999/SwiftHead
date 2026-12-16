"""Compact verifier for the supported vLLM V2 standard greedy decode contract.

The comparison is with the same approximate shortlist, not the full native head.
No CUDA synchronization on the normal fast path. CPU helpers are test oracles.
"""
import numpy as np
import torch


def eligible(runner, ib, cfg, state, drafts):
    # The scheduler/sampler policy is checked by the caller first.
    # Replicated TP1/TP2 standalone and EAGLE3 share the standard greedy target contract.
    try:
        spec=runner.speculative_config
        rs=runner.rejection_sampler
        if not (cfg.get('compact_greedy','off')!='off' and cfg['temperature']==0
                and state['tp'].world_size in (1,2) and drafts>0
                and spec.method in ('draft_model','eagle3') and spec.draft_sample_method=='greedy'
                and spec.rejection_sample_method=='standard'
                and runner.speculator.draft_logits is None
                and not np.any(runner.sampler.needs_logits_processing[ib.idx_mapping_np])
                and not spec.enable_adaptive_verification
                and not getattr(rs,'use_block_verification',False)
                and not getattr(rs,'fly_window_size',0)
                and getattr(rs,'synthetic_conditional_rates',None) is None
                and getattr(rs,'watermark_key',None) is None
                and rs.num_speculative_steps==state['max_drafts']
                and not getattr(ib,'has_structured_output_reqs',False)
                and not getattr(ib,'has_prefill',False)):
            return False
        n=ib.num_reqs; m=ib.logits_indices.numel()
        offsets=ib.cu_num_logits_np
        if len(offsets)!=n+1 or int(offsets[0])!=0 or int(offsets[-1])!=m:
            return False
        lengths=np.diff(offsets)
        if np.any((lengths<1)|(lengths>state['max_drafts']+1)):
            return False
        if m!=n+drafts:return False
        tensors=(ib.cu_num_logits,ib.input_ids,ib.positions,ib.logits_indices,
                 ib.expanded_idx_mapping,ib.expanded_local_pos,ib.seq_lens,ib.idx_mapping)
        return all(z.is_cuda and z.ndim==1 and z.is_contiguous() and
                   z.device==ib.logits_indices.device and z.dtype in (torch.int32,torch.int64) for z in tensors)
    except (AttributeError,TypeError,ValueError,IndexError):
        return False


def compact_argmax(values, ids):
    if values.ndim!=2 or values.shape!=ids.shape or not values.shape[1]:
        raise ValueError('invalid shortlist')
    if not values.is_cuda:
        v=values.float().masked_fill(values.isnan(),-torch.inf)
        best=v.amax(1,keepdim=True)
        i=ids.long().masked_fill(v!=best,torch.iinfo(torch.int64).max).amin(1)
        return torch.where(best[:,0].isneginf(),0,i)
    import triton
    from ..kernels.compact_verify import shortlist_argmax
    values=values.contiguous();ids=ids.contiguous()
    m,k=values.shape
    result=torch.empty(m,device=values.device,dtype=torch.int64)
    shortlist_argmax[(m,)](values,ids,result,k,values.stride(0),ids.stride(0),
                            triton.next_power_of_2(k),num_warps=4 if k<=1024 else 8)
    return result


def prefix_verify(winners, drafts, offsets, max_drafts):
    """drafts are aligned to input rows; draft for target row i lives at i+1."""
    n=offsets.numel()-1; width=max_drafts+1
    sampled=torch.full((n,width),-1,device=winners.device,dtype=torch.int64) if not winners.is_cuda else torch.empty((n,width),device=winners.device,dtype=torch.int64)
    counts=torch.empty(n,device=winners.device,dtype=torch.int32)
    if not winners.is_cuda:
        for r,(lo,hi) in enumerate(zip(offsets[:-1].tolist(),offsets[1:].tolist())):
            end=hi-1
            for j in range(lo,hi-1):
                if drafts[j+1]<0 or drafts[j+1]!=winners[j]:
                    end=j;break
            sampled[r,:end-lo+1]=winners[lo:end+1]
            counts[r]=end-lo+1
    else:
        import triton
        from ..kernels.compact_verify import accept_prefix
        accept_prefix[(n,)](winners,drafts,offsets,sampled,counts,width,
                            triton.next_power_of_2(width),num_warps=1)
    return sampled,counts


def compact_result(values, ids, ib, runner, max_drafts):
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from .live_profile import span_call
    winners=span_call('compact_argmax',compact_argmax,values,ids)
    prefill=runner.sampler.req_states.prefill_len.gpu
    draft,_=span_call('compact_draft_gather',gather_draft_sampled,
                      ib.input_ids,ib.positions,ib.logits_indices,
                      ib.expanded_idx_mapping,ib.expanded_local_pos,prefill)
    sampled,counts=span_call('compact_prefix',prefix_verify,winners,draft,ib.cu_num_logits,max_drafts)
    ns,nr=span_call('compact_counts',get_num_sampled_and_rejected,counts,
                    ib.seq_lens,ib.cu_num_logits,ib.idx_mapping,prefill)
    return SamplerOutput(sampled_token_ids=sampled,logprobs_tensors=None,num_nans=None,
                         num_sampled=ns,num_rejected=nr,sampling_mask_tensors=None)


def audit_equal(actual, native):
    """Compare only initialized/emitted positions, not native's unused suffix."""
    if not torch.equal(actual.num_sampled,native.num_sampled) or not torch.equal(actual.num_rejected,native.num_rejected):
        raise RuntimeError('compact greedy audit: sampled/rejected counts differ')
    a,b=actual.sampled_token_ids,native.sampled_token_ids
    if a.shape!=b.shape:raise RuntimeError('compact greedy audit: sampled shape differs')
    mask=torch.arange(a.shape[1],device=a.device)[None,:]<actual.num_sampled[:,None]
    if not torch.equal(a.masked_select(mask),b.masked_select(mask)):
        raise RuntimeError('compact greedy audit: emitted tokens differ')
