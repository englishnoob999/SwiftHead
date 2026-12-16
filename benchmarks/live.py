"""Experimental vLLM 0.34.0 Qwen3 decode adapter with vocabulary sharding."""
import functools, inspect, json, os
from collections import Counter
from pathlib import Path
from .live_draft import DRAFT_METHODS, TARGET_METHODS, install_draft_head
from .live_policy import Policy, allowed

_installed=False
_stats=Counter()
_info={}
_runtimes=[]
_draft_graph_counters=[]


def stats():
    return dict(info=dict(_info),counts=dict(_stats))


def reset_stats():
    _stats.clear()


def worker_stats(worker, *, reset=False):
    """Collect coverage in the GPU worker, including multiprocess executors."""
    result = stats()
    # Device-side counters include real graph replays, not just Python capture.
    counts = Counter(result['counts'])
    for counter in _draft_graph_counters:
        counts.update(counter.snapshot(reset=reset))
    result['counts'] = dict(counts)
    if reset:
        for runtime in _runtimes: runtime.freeze()
        reset_stats()
    return result


class SwiftHeadWorkerExtension:
    """Expose route counters through vLLM string-based collective RPC."""

    def swifthead_profile_start(self, *, head_stages=False):
        from .live_profile import LiveProfile
        if not hasattr(self,'_swifthead_live_profile'):
            self._swifthead_live_profile = LiveProfile(self.model_runner)
        return self._swifthead_live_profile.start(head_stages=head_stages)

    def swifthead_profile_stop(self):
        return self._swifthead_live_profile.stop()

    def swifthead_profile_drain(self, *, reset=False):
        return self._swifthead_live_profile.drain(reset=reset)

    def swifthead_prepare_runtime(self):
        for runtime in _runtimes:
            runtime.arm()
            runtime.prepare_buckets()
        return len(_runtimes)

    def swifthead_route_stats(self, *, reset=False):
        return worker_stats(self, reset=reset)


def register(config=None):
    global _installed
    if _installed or (config is None and not os.getenv('SWIFTHEAD_LIVE_CONFIG')): return
    import torch, vllm
    if str(vllm.__version__).split('+',1)[0]!='0.34.0':
        raise RuntimeError('experimental adapter requires vLLM 0.34.0 V2')
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample import sampler as mod
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.distributed import get_tp_group,get_pp_group
    from ..assets import load_asset
    from ..head import SwiftHead
    from .capture import _digest
    from .live_candidates import gather_candidates, gather_greedy_candidates, greedy_candidate, verifier_logits, vocab_partition
    from ..sampler import sample_candidates
    from .compact_verify import eligible as compact_eligible, compact_result, audit_equal
    from .live_profile import span_call
    settings=config if config is not None else json.loads(Path(os.environ['SWIFTHEAD_LIVE_CONFIG']).read_text())
    method=settings['method']
    target_swifthead=method in TARGET_METHODS
    draft_enabled=method in DRAFT_METHODS
    old_load=GPUModelRunner.load_model; old_execute=GPUModelRunner.execute_model; old_sample=GPUModelRunner.sample
    if method!='swifthead-draft':
        if tuple(inspect.signature(old_sample).parameters)!=('self','hidden_states','input_batch','grammar_output') or 'scheduler_output' not in inspect.signature(old_execute).parameters:
            raise RuntimeError('vLLM V2 runner API differs from supported source')
    k,p,t=(None,None,None) if method=='swifthead-draft' else (settings['top_k'],settings['top_p'],settings['temperature'])

    @functools.wraps(old_load)
    @torch.inference_mode()
    def load(self,*args,**kwargs):
        out=old_load(self,*args,**kwargs)
        cfg=settings
        if settings.get('serving'):
            from ..plugin import serve_worker_config
            cfg=serve_worker_config(settings,self)
            if type(self.model) is not Qwen3ForCausalLM:
                raise RuntimeError('SwiftHead serving requires a Qwen3 target model')
        tp=get_tp_group()
        if draft_enabled:
            draft_info=install_draft_head(self,cfg,_stats,_runtimes,_draft_graph_counters)
            if isinstance(getattr(self,'model_memory_usage',None),(int,float)):
                self.model_memory_usage+=draft_info['draft_extra_allocated_bytes']
            _info.update(draft_info)
            if cfg.get('draft_coarse_backend','packed')!='packed':
                from .startup_memory import release_startup_cache
                _info['draft_memory_after_prepare']=release_startup_cache(
                    torch.device('cuda',torch.cuda.current_device()), 'after_draft_prepare')
        if method=='swifthead-draft':
            _info.update(ready=True,method=method,vllm=str(vllm.__version__),
                         tp_rank=tp.rank_in_group,tensor_parallel_size=tp.world_size,
                         speculative_method=self.speculative_config.method)
            print('[swifthead live] ready',_info,flush=True)
            return out
        model=self.model; mc=self.model_config; hf=mc.hf_config
        if get_pp_group().world_size!=1 or type(model) is not Qwen3ForCausalLM:
            raise RuntimeError('SwiftHead requires a Qwen3 target with pipeline parallel size 1')
        lm=model.lm_head; lp=model.logits_processor; w=lm.weight
        if (type(self.model_state) is not DefaultModelState or type(self.sampler) is not mod.Sampler
            or getattr(self,'lora_config',None) is not None or w.dtype!=torch.float16 or not w.is_contiguous() or mc.dtype!=torch.float16
            or getattr(hf,'tie_word_embeddings',True) or w.ndim!=2 or w.shape[1]!=hf.hidden_size or lm.tp_size!=tp.world_size
            or not isinstance(lm.quant_method,(UnquantizedEmbeddingMethod,UnquantizedLinearMethod)) or getattr(lm,'bias',None) is not None
            or getattr(lp,'head_dtype',None) not in (None,torch.float16) or getattr(lp,'soft_cap',None) is not None
            or getattr(lp,'logits_as_input',False) or float(getattr(lp,'scale',1.))!=1. or lp.org_vocab_size!=hf.vocab_size
            or lm.num_embeddings!=lm.org_vocab_size or lm.org_vocab_size!=hf.vocab_size):
            raise RuntimeError('unsupported head; require untied FP16 Qwen3 with a plain lm_head')
        spec=self.speculative_config
        if self.batch_sharder is not None:
            raise RuntimeError('SwiftHead TP requires vLLM batch-sharded sampling to be disabled')
        if not target_swifthead and (tp.world_size!=1 or spec is not None):
            raise RuntimeError('TP and speculative decoding require the SwiftHead method')
        max_drafts=0
        if spec is not None:
            if (type(self.rejection_sampler) is not RejectionSampler or self.speculator is None
                or spec.rejection_sample_method!='standard' or spec.enable_adaptive_verification
                or not spec.speculator_config.proposes_draft_tokens):
                raise RuntimeError('SwiftHead requires standard target verification without adaptive verification')
            max_drafts=spec.num_speculative_tokens
        start,rows,budget=vocab_partition(hf.vocab_size,w.shape[0],tp.rank_in_group,tp.world_size,
                                          cfg.get('candidates',hf.vocab_size))
        if (lm.shard_indices.org_vocab_start_index,lm.shard_indices.org_vocab_end_index)!=(start,start+rows):
            raise RuntimeError('unexpected vLLM vocabulary shard mapping')
        if tp.world_size>1 and hf.vocab_size>2**24:
            raise RuntimeError('TP greedy score/ID exchange requires vocab <= 2**24')
        if t!=0 and not 0<=k<=budget*tp.world_size:
            raise ValueError('top_k exceeds the number of gathered candidates')
        if cfg.get('asset') and tp.world_size>1:
            raise ValueError('omit the full-vocabulary asset for TP; workers fit their local shards')
        w=w[:rows]
        before=torch.cuda.memory_allocated(w.device)
        meta=dict(n=rows,k=w.shape[1],vocab=rows,sha256_fp16=_digest(w))
        if target_swifthead:
            if cfg.get('asset'):
                h=load_asset(w,meta,cfg['asset'])
            else:
                h=SwiftHead(w,bits=cfg['bits'],iters=cfg.get('fit_iters',6))
            if h.weight_bits!=cfg['bits']: raise RuntimeError('asset bit width mismatch')
        else:
            from .clustering import get_flash
            from .flashhead import FlashIndex
            c,mp,_=get_flash(w,meta['sha256_fp16'],cfg['flash_cluster_size'],cfg['cluster_iters'],cfg['cluster_seed'],Path(cfg['cluster_cache']))
            h=FlashIndex(w,c,mp,'fp16')
            if not 0<cfg['flash_probes']<=h.c:raise ValueError('invalid FlashHead probes')
        from ..selection import resolve_selector
        requested_selector=cfg.get('selector','auto')
        selector=resolve_selector(requested_selector,w.device,head_graph=cfg.get('head_graph',False) or cfg.get('target_head_graph',False))
        _info.update(target_selector_requested=requested_selector,target_selector=selector,
                     target_selector_sm=list(torch.cuda.get_device_capability(w.device)))
        self._swifthead_state=dict(head=h,tp=tp,start=start,budget=budget,vocab=hf.vocab_size,selector=selector,
                                   policy=Policy(k,p,t),batch=(0,0),max_drafts=max_drafts)
        if target_swifthead and (cfg.get('head_graph') or cfg.get('target_head_graph') or cfg.get('head_autotune') or cfg.get('target_coarse_backend','packed')!='packed' or cfg.get('refiner')=='auto' or selector in ('tune','tune-local')):
            from .live_runtime import LiveRuntime
            report={};_info['target_runtime']=report
            hybrid=None
            if cfg.get('target_coarse_backend','packed')!='packed' or cfg.get('refiner')=='auto' or selector in ('tune','tune-local'):
                from .hybrid_backend import HybridBackend
                from .startup_memory import release_startup_cache
                _info['target_memory_before_humming']=release_startup_cache(w.device, 'before_target_humming')
                hybrid=HybridBackend(h,budget,selector,cfg['refiner'],cfg['target_coarse_backend'],
                    graph=bool(cfg.get('head_graph') or cfg.get('target_head_graph')),native_allowed=t==0 and tp.world_size==1,
                    weight_sha=meta['sha256_fp16'],role='target',fit_iters=cfg.get('fit_iters',6))
                _info['target_hybrid']=hybrid.info()
                _info['target_memory_after_humming']=release_startup_cache(w.device, 'after_target_humming')
            runtime=LiveRuntime(h,budget,selector,cfg['refiner'],
                graph=cfg.get('head_graph',False) or cfg.get('target_head_graph',False),autotune=cfg.get('head_autotune',False),
                greedy=t==0 and spec is None and tp.world_size==1,
                report=report,counters=_stats,role='target',
                buckets=cfg.get('target_graph_sizes') if cfg.get('target_head_graph') or cfg.get('serving') else None,hybrid=hybrid)
            self._swifthead_state['runtime']=runtime;_runtimes.append(runtime)
            # Previously these independent target-head graphs were allocated by
            # RPC *after* vLLM had already reserved KV cache and model graphs.
            # Allocate and account for them at model load in unified mode.
            # Keep the runtime disarmed until the existing post-init RPC.
            if cfg.get('serving') or (hybrid is not None and hybrid.unified is not None and runtime.graph and runtime.buckets):
                from .startup_memory import release_startup_cache
                _info['target_memory_before_graphs']=release_startup_cache(w.device,'before_target_graphs')
                runtime.prepare_buckets()
                if not cfg.get('serving'):runtime.active=False
                _info['target_memory_after_graphs']=release_startup_cache(w.device,'after_target_graphs')
        extra=max(0,torch.cuda.memory_allocated(w.device)-before)
        if isinstance(getattr(self,'model_memory_usage',None),(int,float)):self.model_memory_usage+=extra
        _info.update(ready=True,method=cfg['method'],weight_sha=meta['sha256_fp16'],extra_allocated_bytes=extra,
                     execution='optional local head graph' if cfg.get('head_graph') or cfg.get('target_head_graph') else 'eager candidate projection',vllm=str(vllm.__version__),
                     tp_rank=tp.rank_in_group,tensor_parallel_size=tp.world_size,
                     vocab_start=start,vocab_end=start+rows,candidates_per_rank=budget,
                     speculative_method=spec.method if spec is not None else None,
                     compact_greedy=cfg.get('compact_greedy','off'))
        print('[swifthead live] ready',_info,flush=True)
        return out

    @functools.wraps(old_execute)
    def execute(self,*args,**kwargs):
        state=getattr(self,'_swifthead_state',None)
        if state is None:
            return old_execute(self,*args,**kwargs)
        scheduled=args[0] if args else kwargs['scheduler_output']
        m=state['policy'].update(scheduled,max_drafts=state['max_drafts'])
        drafts=sum(map(len,scheduled.scheduled_spec_decode_tokens.values())) if m else 0
        state['batch']=(m,drafts)
        try: return old_execute(self,*args,**kwargs)
        except BaseException:state['batch']=(0,0);raise

    @functools.wraps(old_sample)
    @torch.inference_mode()
    def sample(self,hidden_states,input_batch,grammar_output):
        cfg=settings
        ib=input_batch; s=self.sampler
        state=getattr(self,'_swifthead_state',None)
        if state is None:return old_sample(self,hidden_states,ib,grammar_output)
        m,drafts=state['batch'];state['batch']=(0,0);h=state['head']
        if torch.cuda.is_current_stream_capturing():return old_sample(self,hidden_states,ib,grammar_output)
        logit_rows=ib.logits_indices.numel()
        _stats['seen_rows']+=logit_rows
        if ib.num_draft_tokens:
            _stats['verification_rows']+=logit_rows
            _stats['draft_tokens']+=ib.num_draft_tokens
        def stock(reason):
            _stats['stock_rows']+=logit_rows;_stats['stock_'+reason]+=1
            return old_sample(self,hidden_states,ib,grammar_output)
        if not m:return stock('non_decode_or_policy')
        _stats['eligible_rows']+=m+drafts
        if not allowed(s,ib,grammar_output,self,k,p,t,mod.Sampler,m,drafts=drafts):return stock('runtime_contract')
        x=hidden_states; inds=ib.logits_indices;mapping=ib.expanded_idx_mapping
        width=h.k if target_swifthead else h.d
        if x.ndim!=2 or x.shape[1]!=width:
            return stock('geometry')
        if x.dtype!=torch.float16 or logit_rows!=m+drafts or mapping.numel()!=logit_rows:return stock('geometry')
        if cfg.get('serving') and not state.get('serving_decode_logged'):
            print(f'[swifthead live] serving target decode: M={logit_rows}, TP rank={state["tp"].rank_in_group}',flush=True)
            state['serving_decode_logged']=True
        runtime=state.get('runtime')
        if runtime is None:x=x.index_select(0,inds.long()).contiguous()
        else:inds=inds if inds.dtype in (torch.int32,torch.int64) else inds.long()
        if state['max_drafts']:
            if runtime:
                values,ids=span_call('target_head',runtime.from_hidden,x,inds)
            else:
                values,ids=span_call('target_head',h.candidates,x,state['budget'],selector=state['selector'],refiner=cfg['refiner'])
            use_compact=compact_eligible(self,ib,cfg,state,drafts)
            local_values,local_ids=values,ids
            if use_compact and state['tp'].world_size>1:
                values,ids=span_call('target_gather_candidates',gather_greedy_candidates,values,ids,state['start'],state['tp'])
                _stats['target_tp_winner_rows']+=logit_rows
            else:
                values,ids=span_call('target_gather_candidates',gather_candidates,values,ids,state['start'],state['tp'])
            if use_compact:
                result=span_call('compact_verify',compact_result,values,ids,ib,self,state['max_drafts'])
                _stats['compact_verify_calls']+=1;_stats['compact_verify_rows']+=logit_rows
                _stats['compact_verify_requests']+=m
                if cfg.get('compact_greedy')=='audit':
                    audit_values,audit_ids=values,ids
                    if state['tp'].world_size>1:
                        audit_values,audit_ids=gather_candidates(local_values,local_ids,state['start'],state['tp'])
                    logits=span_call('audit_dense_expand',verifier_logits,audit_values,audit_ids,state['vocab'])
                    native=span_call('audit_native_verify',self.rejection_sampler,logits,ib,self.speculator.draft_logits)
                    audit_equal(result,native)
                    _stats['compact_audit_rows']+=logit_rows
            else:
                logits=span_call('target_dense_expand',verifier_logits,values,ids,state['vocab'])
                _stats['target_dense_expand_rows']+=logit_rows
                if drafts:
                    result=span_call('target_dense_verify',self.rejection_sampler,logits,ib,self.speculator.draft_logits)
                    _stats['dense_verify_rows']+=logit_rows
                    if cfg.get('compact_greedy','off')!='off':_stats['compact_verify_ineligible_calls']+=1
                else:
                    result=span_call('target_dense_sampler',s,logits,ib)
            if drafts:
                _stats['fast_verification_rows']+=logit_rows
                _stats['fast_draft_tokens']+=drafts
            _stats['fast_rows']+=logit_rows
            return result,result.num_sampled,result.num_rejected
        # Per-request seed and token position, not global RNG or native RNG equivalence.
        if runtime is not None and runtime.greedy:
            token=runtime.from_hidden(x,inds)
            _stats['fast_rows']+=m;_stats[f'fast_m{m}_calls']+=1
            ns,nr=get_num_sampled_and_rejected(ib.seq_lens.new_ones(ib.num_reqs),ib.seq_lens,ib.cu_num_logits,ib.idx_mapping,s.req_states.prefill_len.gpu)
            result=SamplerOutput(sampled_token_ids=token.view(-1,1),logprobs_tensors=None,num_nans=None,num_sampled=ns,num_rejected=nr,sampling_mask_tensors=None)
            return result,ns,nr
        if t==0:
            u=torch.zeros(m,device=x.device,dtype=torch.float32)
        else:
            from ..kernels.live_rng import request_uniform
            seeds=s.sampling_states.seeds.gpu; pos=ib.positions
            if any(z.ndim!=1 or not z.is_contiguous() or z.device!=x.device or z.dtype not in (torch.int32,torch.int64) for z in (seeds,pos,mapping,inds)):
                return stock('rng_geometry')
            u=torch.empty(m,device=x.device,dtype=torch.float32)
            request_uniform[(m,)](seeds,pos,mapping,inds,u,num_warps=1)
        sample_kw=dict(top_k=1 if t==0 else k,top_p=1. if t==0 else p,temperature=t,uniform=u)
        if target_swifthead:
            values,ids=runtime.from_hidden(x,inds) if runtime else h.candidates(x,state['budget'],selector=state['selector'],refiner=cfg['refiner'])
            if state['tp'].world_size>1 and sample_kw['top_k']==1:
                values,ids=span_call('target_gather_candidates',gather_greedy_candidates,values,ids,state['start'],state['tp'])
                _stats['target_tp_winner_rows']+=m
            else:
                values,ids=gather_candidates(values,ids,state['start'],state['tp'])
            token=sample_candidates(values,ids,**sample_kw)
        else:
            import triton
            from ..kernels.flash_sparse import flash_sparse
            probes=cfg['flash_probes'];cs=h.select(x,probes);ids=h.map[cs].reshape(m,probes*h.size)
            vals=torch.empty((m,probes*h.size),device=x.device,dtype=x.dtype);b=min(4,h.size)
            flash_sparse[(m,probes,triton.cdiv(h.size,b))](x,h.packed,cs,vals,h.d,h.size,probes,b,triton.next_power_of_2(h.d),num_warps=8,enable_fp_fusion=False)
            token=sample_candidates(vals,ids,**sample_kw)
        _stats['fast_rows']+=m;_stats[f'fast_m{m}_calls']+=1
        ns,nr=get_num_sampled_and_rejected(ib.seq_lens.new_ones(ib.num_reqs),ib.seq_lens,ib.cu_num_logits,ib.idx_mapping,s.req_states.prefill_len.gpu)
        result=SamplerOutput(sampled_token_ids=token.view(-1,1),logprobs_tensors=None,num_nans=None,num_sampled=ns,num_rejected=nr,sampling_mask_tensors=None)
        return result,ns,nr
    GPUModelRunner.load_model=load
    if method!='swifthead-draft':
        GPUModelRunner.execute_model=execute
        GPUModelRunner.sample=sample
    _installed=True
