"""Isolated matched V1 benchmark. Upstream FlashHead is not patched for speed.
Experimental SwiftHead adapter for greedy TP1 only; no general serving API.
"""
import functools, inspect, json, os, sys, time, statistics, hashlib
from pathlib import Path
from .common import dump, csvwrite, gpu_snapshot


def swift_adapter(a):
    import torch
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.v1.sample.sampler import Sampler, SamplerOutput
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from ..head import SwiftHead
    from .capture import _digest
    old=LogitsProcessor._get_logits;old_sample=Sampler.forward
    if tuple(inspect.signature(old).parameters)!=('self','hidden_states','lm_head','embedding_bias'):
        raise RuntimeError('Unsupported V1 LogitsProcessor API')
    state=dict(head=None,source=None,fast=0,sampled=0,audit=False,enabled=False)
    @functools.wraps(old)
    def head(self,hidden_states,lm_head,embedding_bias=None):
        if not state['enabled'] or hidden_states.ndim!=2 or hidden_states.shape[0]!=1:return old(self,hidden_states,lm_head,embedding_bias)
        if state['head'] is None:
            w=lm_head.weight
            if (w.dtype!=torch.bfloat16 or hidden_states.dtype!=torch.bfloat16 or embedding_bias is not None or getattr(lm_head,'tp_size',1)!=1 or not isinstance(lm_head.quant_method,(UnquantizedEmbeddingMethod,UnquantizedLinearMethod)) or getattr(self,'scale',1.)!=1. or getattr(self,'soft_cap',None) is not None or getattr(self,'logits_as_input',False) or w.ndim!=2 or w.shape[1]!=hidden_states.shape[1] or w.shape[0]<self.org_vocab_size):
                raise RuntimeError('unsupported official-model head: need unquantized BF16 LM head, TP1, no logits transforms')
            w=w[:self.org_vocab_size].half().contiguous()
            if a['candidates']>len(w) or not bool(torch.isfinite(w).all()):raise RuntimeError('invalid candidate count or FP16 weight overflow')
            state['source']=lm_head;state['weight_sha256_fp16']=_digest(w)
            state['head']=SwiftHead(w,a['bits'],iters=a['fit_iters'])
            state['uniform']=torch.zeros(1,device=w.device,dtype=torch.float32)
        if state['source'] is not lm_head:raise RuntimeError('unexpected second LM head')
        token=state['head'].sample(hidden_states.half().contiguous(),a['candidates'],temperature=0.,top_k=1,top_p=1.,uniform=state['uniform'],route='pop_shared',warps=8,rp=2,tile=4,selector='individual',refiner='tiled')
        if state['audit']:state['fast']+=1
        return token.view(1,1).to(torch.int32)
    @functools.wraps(old_sample)
    def sample(self,logits,sampling_metadata,*args,**kwargs):
        if logits.dtype==torch.int32 and logits.ndim==2 and logits.shape[-1]==1:
            if not sampling_metadata.all_greedy or sampling_metadata.max_num_logprobs is not None or not sampling_metadata.no_penalties or sampling_metadata.allowed_token_ids_mask is not None or sampling_metadata.bad_words_token_ids:raise RuntimeError('matched SwiftHead path supports only plain greedy requests')
            if state['audit']:state['sampled']+=1
            return SamplerOutput(sampled_token_ids=logits,logprobs_tensors=None)
        return old_sample(self,logits,sampling_metadata,*args,**kwargs)
    LogitsProcessor._get_logits=head;Sampler.forward=sample
    return state


def request_metrics(out):
    """Use engine timestamps only when exposed; do not substitute wall time for TPOT."""
    m=getattr(out,'metrics',None)
    if m is None:return None,None
    def field(k):return m.get(k) if isinstance(m,dict) else getattr(m,k,None)
    first,last,arrival=field('first_token_time'),field('last_token_time'),field('arrival_time')
    ttft=(first-arrival)*1000 if first is not None and arrival is not None and first>=arrival else None
    n=len(out.outputs[0].token_ids)
    tpot=(last-first)*1000/(n-1) if first is not None and last is not None and last>=first and n>1 else None
    return ttft,tpot


def main():
    a=json.loads(Path(sys.argv[1]).read_text());root=Path(a['root']);method=a['method']
    # upstream's metadata path is process-global under tempfile.gettempdir(); isolate it.
    tmp=root/'tmp';tmp.mkdir();os.environ.update(TMPDIR=str(tmp),TEMP=str(tmp),TMP=str(tmp))
    import tempfile;tempfile.tempdir=str(tmp)
    os.environ.pop('SWIFTHEAD_CAPTURE_DIR',None);os.environ.pop('SWIFTHEAD_LIVE_CONFIG',None)
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER='0',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_PLUGINS='flash_head',FLASHHEAD_ENABLED='1' if method=='flashhead' else '0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    import torch, vllm, flash_head
    from vllm import LLM, SamplingParams
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.v1.sample.sampler import Sampler
    from transformers import AutoTokenizer
    from .prompts import prompt_bank
    from .tasks import score
    if not hasattr(LogitsProcessor,'_get_logits'):
        raise RuntimeError('Installed vLLM lacks the upstream FlashHead V1 _get_logits API. Use a compatible vLLM release for ALL methods; do not patch upstream.')
    original_logits=LogitsProcessor._get_logits;original_sampler=Sampler.forward
    flash_head.register()
    if method=='flashhead':
        if original_logits is LogitsProcessor._get_logits or original_sampler is Sampler.forward:raise RuntimeError('upstream plugin did not install both hooks')
    elif original_logits is not LogitsProcessor._get_logits or original_sampler is not Sampler.forward:raise RuntimeError('FLASHHEAD_ENABLED=0 did not disable upstream hooks')
    state=swift_adapter(a) if method=='swifthead' else None
    tok=AutoTokenizer.from_pretrained(a['model'],local_files_only=True)
    def prepare(text,count):
        text=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True) if getattr(tok,'chat_template',None) else text
        ids=tok.encode(text,add_special_tokens=False)
        if len(ids)+count>a['max_model_len']:raise ValueError('prompt+output exceeds context; no truncation')
        return dict(prompt_token_ids=ids)
    def generate(inp,count,seed,ignore_eos):
        sp=SamplingParams(temperature=0.,top_k=-1,top_p=1.,max_tokens=count,ignore_eos=ignore_eos,seed=seed)
        return llm.generate([inp],sp,use_tqdm=False)[0]
    opts=dict(model=a['model'],dtype='bfloat16',tensor_parallel_size=1,enforce_eager=True,max_num_seqs=1,enable_prefix_caching=False,max_model_len=a['max_model_len'],gpu_memory_utilization=a['gpu_memory_utilization'],seed=a['seed'],trust_remote_code=True)
    llm=LLM(**opts)
    if state is not None:state['enabled']=True
    tasks=json.loads(Path(a['tasks']).read_text());inputs=[prepare(t['prompt'],a['max_tokens']) for t in tasks]
    warm=prepare(prompt_bank()[0],a['warmup_tokens'])
    def audit():
        # Audit a separate, fixed-length generation, not timed. No changes to upstream computations.
        count=0;probes=None
        if method=='flashhead':
            from flash_head.flash_head import FlashHead
            orig=FlashHead.get_next_token
            @functools.wraps(orig)
            def observed(self,*args,**kwargs):
                nonlocal count,probes
                y=orig(self,*args,**kwargs);count+=int(y.numel());probes=int(self.n_probes);return y
            FlashHead.get_next_token=observed
        elif state is not None:
            state.update(audit=True,fast=0,sampled=0)
        try:
            out=generate(warm,a['warmup_tokens'],a['seed'],True)
            n=len(out.outputs[0].token_ids)
        finally:
            if method=='flashhead':FlashHead.get_next_token=orig
            if state is not None:state['audit']=False
        if state is not None:
            count=state['fast']
            if state['sampled']!=count:raise RuntimeError('SwiftHead sampler route mismatch')
        if n!=a['warmup_tokens'] or (method!='stock' and count!=n):raise RuntimeError(f'fast route audit failed: method={method} fast_rows={count} expected={n}; no accelerated result')
        return dict(generated=n,fast_rows=count,official_n_probes=probes,swift_weight_sha256_fp16=state.get('weight_sha256_fp16') if state else None)
    pre=audit();dump(root/'warmup.json',pre)
    gpu_before=gpu_snapshot();rows=[]
    for t,inp in zip(tasks,inputs):
        torch.cuda.synchronize();start=time.perf_counter();out=generate(inp,a['max_tokens'],a['seed']+t['index'],a['mode']=='speed');torch.cuda.synchronize();elapsed=time.perf_counter()-start
        z=out.outputs[0];n=len(z.token_ids)
        if list(out.prompt_token_ids)!=inp['prompt_token_ids'] or (a['mode']=='speed' and n!=a['max_tokens']):raise RuntimeError('input or fixed output length mismatch')
        ttft,tpot=request_metrics(out)
        row=dict(index=t['index'],prompt_ids_sha256=hashlib.sha256(json.dumps(inp['prompt_token_ids']).encode()).hexdigest(),prompt_tokens=len(inp['prompt_token_ids']),output_tokens=n,elapsed_s=elapsed,ttft_ms=ttft,tpot_ms=tpot,output=z.text,token_ids=list(z.token_ids),finish_reason=z.finish_reason)
        if a['mode']=='dataset':row['prediction'],row['correct']=score(t['task'],z.text,t['gold']);row['gold']=t['gold']
        rows.append(row);dump(root/'responses.json',rows)
        print('completed',len(rows),'/',len(tasks),flush=True)
    gpu_after=gpu_snapshot();post=audit();dump(root/'routes.json',dict(before=pre,after=post));dump(root/'gpu.json',dict(before=gpu_before,after=gpu_after))
    n=sum(r['output_tokens'] for r in rows);s=sum(r['elapsed_s'] for r in rows)
    def avg(k):
        xs=[r[k] for r in rows if r[k] is not None];return statistics.mean(xs) if xs else None
    result=dict(method=method,bits=a['bits'],candidates=a['candidates'] if state else None,official_n_probes=post['official_n_probes'],requests=len(rows),output_tokens=n,elapsed_s=s,output_tok_s=n/s,wall_ms_per_output_token=1000*s/n,mean_ttft_ms=avg('ttft_ms'),mean_tpot_ms=avg('tpot_ms'),dtype='bfloat16',swift_internal_dtype='float16' if state else None,runner='V1',execution='eager',temperature=0.,batch_size=1,route_audit_pass=True,vllm_version=vllm.__version__,torch_version=torch.__version__,flashhead_version=a['flash_head_version'])
    if a['mode']=='dataset':result.update(correct=sum(r['correct'] for r in rows),accuracy=sum(r['correct'] for r in rows)/len(rows))
    csvwrite(root/'requests.csv',[{k:v for k,v in r.items() if k not in ('output','token_ids')} for r in rows]);dump(root/'summary.json',result)

if __name__=='__main__':main()
