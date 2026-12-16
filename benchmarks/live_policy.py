"""Restricted vLLM V2 decode contract; unsupported requests use stock sampling.
Derived from the scheduler guard in original v120_eval/policy.py, without certification.
"""
import struct

def f32(x):
    return struct.unpack('f', struct.pack('f',x))[0]


def safe(p, k, top_p, temperature):
    try:
        if not (f32(p.temperature)==f32(temperature)
                and p.min_p==0 and p.repetition_penalty==1 and p.frequency_penalty==0
                and p.presence_penalty==0 and p.min_tokens==0 and p.logprobs is None
                and p.prompt_logprobs is None and p.n==1):
            return False
        if temperature!=0 and not (p.seed is not None and p.top_k==k and f32(p.top_p)==f32(top_p)):
            return False
        return all(getattr(p,x,None) in (None,[],{},()) for x in (
            'logit_bias','allowed_token_ids','bad_words','bad_words_token_ids','structured_outputs',
            'guided_decoding','logits_processors','extra_args','logprob_token_ids','thinking_token_budget'))
    except (AttributeError,TypeError,ValueError,OverflowError):
        return False


class Policy:
    def __init__(self,k,p,t):
        self.k,self.p,self.t=k,p,t; self.requests={}

    def update(self,s,*,max_drafts=0):
        for rid in getattr(s,'finished_req_ids',()) or (): self.requests.pop(rid,None)
        new=getattr(s,'scheduled_new_reqs',None); cached=getattr(s,'scheduled_cached_reqs',None)
        counts=getattr(s,'num_scheduled_tokens',None); drafts=getattr(s,'scheduled_spec_decode_tokens',None)
        if any(x is None for x in (new,cached,counts,drafts)): return 0
        for r in new:
            tokens=getattr(r,'prompt_token_ids',None)
            self.requests[r.req_id]=(len(tokens) if tokens is not None else None,
                safe(getattr(r,'sampling_params',None),self.k,self.p,self.t))
        m=len(counts)
        if new or m<1 or not drafts.keys()<=counts.keys(): return 0
        ids=getattr(cached,'req_ids',None); computed=getattr(cached,'num_computed_tokens',None)
        produced=getattr(cached,'num_output_tokens',None)
        if any(x is None or len(x)!=m for x in (ids,computed,produced)) or set(ids)!=set(counts): return 0
        for rid,c,o in zip(ids,computed,produced):
            prompt,allowed=self.requests.get(rid,(None,False))
            num_drafts=len(drafts.get(rid,()))
            if not (allowed and prompt is not None and c>=prompt and o>0
                    and num_drafts<=max_drafts and counts[rid]==1+num_drafts): return 0
        return m


def allowed(s,ib,grammar,runner,k,p,t,sampler_type,m,*,drafts=0):
    try:
        if (type(s) is not sampler_type or grammar is not None or ib.num_reqs!=m or ib.num_draft_tokens!=drafts
            or len(ib.idx_mapping_np)!=m or runner.batch_sharder is not None
            or s.compute_nans or s.return_sampling_mask or s.trace_replay_state is not None or s.use_xpu_sampler): return False
        if [type(x).__name__ for x in s.logits_processors]!=['LogitBiasState','PenaltiesState','BadWordsState']: return False
        idx=ib.idx_mapping_np; st=s.sampling_states
        if len(set(int(i) for i in idx))!=m or s.get_logprobs_dims(idx) is not None: return False
        for i in idx:
            i=int(i)
            if i<0 or (s.thinking_budget_state.enabled and bool(s.thinking_budget_state.use_thinking_budget[i])): return False
            if not (float(st.min_p.np[i])==0. and f32(st.temperature.np[i])==f32(t)): return False
            if t!=0 and not (int(st.top_k.np[i])==k and f32(st.top_p.np[i])==f32(p) and bool(st.seeds_set[i])): return False
        return True
    except (AttributeError,IndexError,TypeError,ValueError,OverflowError):
        return False
