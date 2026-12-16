"""One isolated vLLM E2E evaluation process."""
import json, os, sys, time
from pathlib import Path
from .common import dump, csvwrite
from .tasks import score
from .live_draft import DRAFT_METHODS, TARGET_METHODS


def collect_routes(llm, tp_size, *, reset=False):
    workers=llm.collective_rpc("swifthead_route_stats",kwargs=dict(reset=reset))
    # Each TP rank processes the same requests. Verify counts instead of summing them.
    by_rank=sorted(workers,key=lambda worker:worker['info'].get('tp_rank',-1))
    ranks=[worker['info'].get('tp_rank') for worker in by_rank]
    if ranks!=list(range(tp_size)) or not all(worker['info'].get('ready') for worker in by_rank):
        raise RuntimeError('SwiftHead was not initialized on all tensor-parallel workers')
    counts=by_rank[0]['counts']
    def shared(c):
        return {k:v for k,v in c.items() if not (k.startswith(('target_detail_','draft_detail_')) or k in {f'{r}_{b}_rows' for r in ('target','draft') for b in ('packed','humming','compact','native')})}
    if any(shared(worker['counts'])!=shared(counts) for worker in by_rank):
        raise RuntimeError(f'SwiftHead route counters disagree across TP ranks: {by_rank}')
    return dict(info=by_rank[0]['info'],counts=counts,workers=by_rank)


def speculative_counts(metrics):
    names = {'num_drafts': 'spec_draft_steps',
             'num_draft_tokens': 'spec_proposed_tokens',
             'num_accepted_tokens': 'spec_accepted_tokens'}
    by_name = {'vllm:spec_decode_' + name: key for name, key in names.items()}
    counts = dict.fromkeys(names.values(), 0)
    for metric in metrics:
        if metric.name in by_name:
            counts[by_name[metric.name]] += metric.value
    return counts


def warmup_batch_sizes(batch_size, *, quick=False, tune=False, graph=False):
    # Preserve exhaustive warmup for the research benchmark; quick mode is a
    # single full-sized batch. Untuned shapes use the existing eager baseline.
    return (batch_size,) if quick or not (tune or graph) else range(1,batch_size+1)


def main():
    config=Path(sys.argv[1]).absolute();a=json.loads(config.read_text());root=Path(a['root'])
    method=a['method']
    quick=bool(a.get('quick_bench',False))
    if method not in ('stock',*TARGET_METHODS,*DRAFT_METHODS):raise RuntimeError('Legacy SIMT E2E is retired; use the upstream plugin separately')
    # Set before importing vLLM; no capture plugin or stale strict-head plugins.
    os.environ.pop('SWIFTHEAD_CAPTURE_DIR',None);os.environ.pop('SWIFTHEAD_LIVE_CONFIG',None)
    accelerated=method!='stock'
    target_accelerated=method in TARGET_METHODS
    draft_accelerated=method in DRAFT_METHODS
    tp_size=a.get('tensor_parallel_size',1)
    speculative=a.get('speculative_config')
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_PLUGINS='swifthead_live' if accelerated else '',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if accelerated:os.environ['SWIFTHEAD_LIVE_CONFIG']=str(config)
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from .prompts import prompt_bank
    tasks=json.loads(Path(a['tasks']).read_text());tok=AutoTokenizer.from_pretrained(a['model'],local_files_only=True)
    def prepare(text):
        if not a['plain_prompt'] and getattr(tok,'chat_template',None):
            template_opts={'enable_thinking':False} if a.get('disable_thinking') else {}
            text=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,**template_opts)
        ids=tok.encode(text,add_special_tokens=False)
        if len(ids)+a['max_tokens']>a['max_model_len']:raise ValueError('prompt + max_tokens exceeds max_model_len; increase it; no truncation')
        return dict(prompt_token_ids=ids)
    def params(seed,count,ignore_eos=False):
        return SamplingParams(temperature=a['temperature'],top_k=a['top_k'] if a['temperature'] else -1,
                              top_p=a['top_p'] if a['temperature'] else 1.,seed=seed,max_tokens=count,ignore_eos=ignore_eos)
    inputs=[prepare(t['prompt']) for t in tasks]
    opts=dict(model=a['model'],dtype='float16',tensor_parallel_size=tp_size,enforce_eager=not a['allow_model_graph'],enable_prefix_caching=False,
              max_model_len=a['max_model_len'],gpu_memory_utilization=a['gpu_memory_utilization'],seed=a['seed'],max_num_seqs=a['batch_size'])
    if tp_size>1:
        # Matched stock/SwiftHead replicated sampling. The plugin requires it.
        opts['enable_batch_sharded_sampling']=False
    if accelerated or a.get('profile_live'):
        opts['worker_extension_cls']='swifthead.benchmarks.live.SwiftHeadWorkerExtension'
    if speculative:
        opts['speculative_config']=speculative
        opts['disable_log_stats']=False
    if a['quantization']:opts['quantization']=a['quantization']
    if a.get('capture_request_sizes') and a['allow_model_graph']:
        from .graph_plan import capture_config
        opts['compilation_config']=capture_config(a['batch_size'])
    startup=time.perf_counter()
    llm=LLM(**opts)
    try:
        if accelerated and (a.get('head_graph') or a.get('head_autotune') or (target_accelerated and (a.get('target_head_graph') or a.get('target_coarse_backend','packed')!='packed' or a.get('refiner')=='auto')) or (draft_accelerated and (a.get('draft_coarse_backend','packed')!='packed' or (a.get('draft_refiner') or a.get('refiner'))=='auto'))):
            armed=llm.collective_rpc('swifthead_prepare_runtime')
            if len(armed)!=tp_size or (not (method=='swifthead-draft' and a.get('allow_model_graph')) and any(not n for n in armed)):
                raise RuntimeError('SwiftHead runtime was not armed on every worker')
        dump(root/'startup.json',dict(load_and_prepare_s=time.perf_counter()-startup,
            max_num_seqs=a['batch_size'],capture_request_sizes=a.get('capture_request_sizes'),
            target_graph_sizes=a.get('target_graph_sizes')))
        batches=a.get('persistent_batches')
        if batches:
            for size in batches:
                subroot=root/f'm{size}';subroot.mkdir()
                sub=dict(a,batch_size=size,root=str(subroot))
                print(f'[swifthead persistent] {method} batch={size}',flush=True)
                measure(llm, sub, tasks[:size], inputs[:size], prepare, params, prompt_bank)
                print(f'[swifthead persistent] {method} batch={size} tok/s='
                      f"{json.loads((subroot/'summary.json').read_text())['output_tok_s']:.2f}",flush=True)
        else:
            measure(llm,a,tasks,inputs,prepare,params,prompt_bank)
    finally:
        # LLM does not consistently expose a public shutdown across versions.
        # Shut down its client explicitly when available, before process exit.
        # Parent process-group cleanup remains the fallback on errors.
        engine=getattr(llm,'llm_engine',None)
        client=getattr(engine,'engine_core',None)
        shutdown=getattr(client,'shutdown',None)
        if callable(shutdown):
            print('[swifthead worker] shutting down EngineCore',flush=True)
            try:
                shutdown()
            except Exception as exc:
                print(f'[swifthead worker] explicit shutdown failed: {exc!r}',flush=True)


def measure(llm,a,tasks,inputs,prepare,params,prompt_bank):
    root=Path(a['root']); method=a['method']; quick=bool(a.get('quick_bench',False))
    accelerated=method!='stock';target_accelerated=method in TARGET_METHODS
    draft_accelerated=method in DRAFT_METHODS;tp_size=a.get('tensor_parallel_size',1)
    speculative=a.get('speculative_config')
    warm=[prepare(prompt_bank()[i%len(prompt_bank())]) for i in range(a['batch_size'])]
    # Warm all ordinary decode batch shapes for both methods, outside timed evaluation.
    warm_sizes=warmup_batch_sizes(len(warm),quick=quick,tune=a.get('head_autotune'),graph=a.get('head_graph'))
    for size in warm_sizes:
        llm.generate(warm[:size],[params(a['seed']+i,a['warmup_tokens'],True) for i in range(size)],use_tqdm=False)
    if a.get('profile_live'):
        hooks=llm.collective_rpc('swifthead_profile_start',kwargs=dict(head_stages=bool(a.get('profile_head_stages'))))
        if len(hooks)!=tp_size or any('sample' not in h for h in hooks):
            raise RuntimeError('actual sample profiling hook not installed')
    empty_stats=dict(info={},counts={},workers=[])
    warmstats=collect_routes(llm,tp_size,reset=True) if accelerated else empty_stats
    dump(root/'warmup.json',warmstats)
    if target_accelerated and not warmstats['counts'].get('fast_rows'):
        raise RuntimeError('Compact path never ran during warmup. See warmup.json; no stock-only result reported as accelerated.')
    if draft_accelerated and not warmstats['counts'].get('draft_head_fast_rows'):
        raise RuntimeError('SwiftHead draft head never ran during warmup. See warmup.json.')
    warm_spec=speculative_counts(llm.get_metrics()) if speculative else {}
    rows=[];elapsed=0.;st=empty_stats
    for start in range(0,len(tasks),a['batch_size']):
        stop=min(len(tasks),start+a['batch_size']);batch=tasks[start:stop]
        pp=[params(a['seed']+r['index'],a['max_tokens'],ignore_eos=quick) for r in batch]
        t0=time.perf_counter()
        results=llm.generate(inputs[start:stop],pp,use_tqdm=False)
        elapsed+=time.perf_counter()-t0
        if len(results)!=len(batch):raise RuntimeError('missing generation results')
        for row,inp,out in zip(batch,inputs[start:stop],results):
            if list(out.prompt_token_ids)!=inp['prompt_token_ids'] or len(out.outputs)!=1:raise RuntimeError('request/output mismatch')
            z=out.outputs[0]
            if quick and len(z.token_ids)!=a['max_tokens']:
                raise RuntimeError(f'fixed-length benchmark expected {a["max_tokens"]} tokens, got {len(z.token_ids)}')
            pred,correct=(None,None) if quick else score(row['task'],z.text,row['gold'])
            rows.append(dict(index=row['index'],gold=row['gold'],prediction=pred,correct=None if quick else bool(correct),output=z.text,
                             token_ids=list(z.token_ids),output_tokens=len(z.token_ids),prompt_tokens=len(out.prompt_token_ids),finish_reason=z.finish_reason))
        if a.get('profile_live'):
            dump(root/'live_profile.json',llm.collective_rpc('swifthead_profile_drain'))
        st=collect_routes(llm,tp_size) if accelerated else empty_stats
        dump(root/'responses.json',rows);dump(root/'routes.json',st)
        print('[swifthead eval]',stop,'/',len(tasks),flush=True)
    if a.get('profile_live'):
        dump(root/'live_profile.json',llm.collective_rpc('swifthead_profile_stop'))
    counts=st['counts'];tokens=sum(r['output_tokens'] for r in rows);decode=sum(max(0,r['output_tokens']-1) for r in rows)
    fast=counts.get('fast_rows',0);observed_decode=max(0,counts.get('seen_rows',0)-len(rows));coverage=fast/observed_decode if observed_decode else 0.
    if target_accelerated and (not fast or fast>observed_decode or observed_decode<decode or coverage<a['min_fast_coverage']):raise RuntimeError(f'SwiftHead decode coverage {coverage:.3f} below requirement or invalid; see routes.json')
    fast_verification=counts.get('fast_verification_rows',0)
    if target_accelerated and speculative and not fast_verification:
        raise RuntimeError('No draft verification ran through SwiftHead. See routes.json; choose a workload that produces drafts.')
    if target_accelerated and speculative and a.get('compact_greedy')=='audit' and a['temperature']==0 and not counts.get('compact_audit_rows'):
        raise RuntimeError('No compact audit rows; see routes.json')
    draft_fast=counts.get('draft_head_fast_rows',0)
    draft_seen=counts.get('draft_head_seen_rows',0)
    draft_coverage=draft_fast/draft_seen if draft_seen else 0.
    if draft_accelerated and (not draft_fast or draft_coverage<a['min_fast_coverage']):
        raise RuntimeError(f'SwiftHead draft coverage {draft_coverage:.3f} below requirement; see routes.json')
    if draft_accelerated and a.get('require_draft_graph') and not counts.get('draft_graph_rows',0):
        raise RuntimeError('No SwiftHead draft graph replay observed during evaluation; see routes.json')
    if target_accelerated and a.get('target_head_graph') and not a.get('profile_head_stages') and not counts.get('target_graph_rows',0):
        raise RuntimeError('No SwiftHead target graph replay observed during evaluation')
    spec_stats={}
    if speculative:
        after=speculative_counts(llm.get_metrics())
        spec_stats={key:after[key]-warm_spec[key] for key in after}
        proposed=spec_stats['spec_proposed_tokens']
        accepted=spec_stats['spec_accepted_tokens']
        steps=spec_stats['spec_draft_steps']
        spec_stats['spec_acceptance_rate']=accepted/proposed if proposed else None
        spec_stats['spec_mean_acceptance_length']=1+accepted/steps if steps else None
    dump(root/'summary.json',dict(method=a['method'],questions=len(rows),quick_bench=quick,correct=None if quick else sum(r['correct'] for r in rows),accuracy=None if quick else sum(r['correct'] for r in rows)/len(rows),unparsed=None if quick else sum(r['prediction'] is None for r in rows),
        output_tokens=tokens,decode_tokens=decode,elapsed_s=elapsed,output_tok_s=tokens/elapsed,compact_rows=fast,observed_decode_rows=observed_decode if target_accelerated else None,decode_compact_coverage=coverage if target_accelerated else None,
        tensor_parallel_size=tp_size,speculative_config=speculative,verification_rows=counts.get('verification_rows',0) if target_accelerated else None,fast_verification_rows=fast_verification if target_accelerated else None,
        compact_greedy=a.get('compact_greedy','off'),compact_verify_rows=counts.get('compact_verify_rows',0),
        target_tp_winner_rows=counts.get('target_tp_winner_rows',0),
        compact_audit_rows=counts.get('compact_audit_rows',0),dense_verify_rows=counts.get('dense_verify_rows',0),
        target_dense_expand_rows=counts.get('target_dense_expand_rows',0),
        target_profile_eager_rows=counts.get('target_profile_eager_rows',0),profile_live=bool(a.get('profile_live')),
        profile_head_stages=bool(a.get('profile_head_stages')),
        draft_bits=a.get('draft_bits') if draft_accelerated else None,draft_head_fast_rows=draft_fast if draft_accelerated else None,
        draft_candidates=a.get('draft_candidates') if draft_accelerated else None,
        draft_head_seen_rows=draft_seen if draft_accelerated else None,
        draft_eager_rows=counts.get('draft_eager_rows',0),
        draft_padding_rows=counts.get('draft_padding_rows',0),
        draft_padding_invalid_ids=counts.get('draft_padding_invalid_ids',0),
        draft_active_invalid_ids=counts.get('draft_active_invalid_ids',0),
        target_humming_rows=counts.get('target_humming_rows',0),target_packed_rows=counts.get('target_packed_rows',0),
        draft_humming_rows=counts.get('draft_humming_rows',0),draft_packed_rows=counts.get('draft_packed_rows',0),
        target_compact_rows=counts.get('target_compact_rows',0),target_native_rows=counts.get('target_native_rows',0),
        draft_compact_rows=counts.get('draft_compact_rows',0),draft_native_rows=counts.get('draft_native_rows',0),
        target_coarse_backend=a.get('target_coarse_backend','packed') if target_accelerated else None,
        draft_coarse_backend=a.get('draft_coarse_backend','packed') if draft_accelerated else None,
        draft_selector=st['info'].get('draft_selector') if draft_accelerated else None,
        target_selector=st['info'].get('target_selector') if target_accelerated else None,
        draft_head_coverage=draft_coverage if draft_accelerated else None,**spec_stats,
        batch_size=a['batch_size'],max_tokens=a['max_tokens'],temperature=a['temperature'],top_k=a['top_k'] if a['temperature'] else 1,top_p=a['top_p'] if a['temperature'] else 1.,
        execution='model graph + independent target head graph' if target_accelerated and a.get('target_head_graph') and a['allow_model_graph'] else ('local head graph requested' if accelerated and (a.get('head_graph') or (target_accelerated and a.get('target_head_graph'))) else ('model graph requested, draft head in model graph' if a['allow_model_graph'] and draft_accelerated else ('model graph requested, target head eager' if a['allow_model_graph'] else 'model/head eager'))),
        target_graph_rows=counts.get('target_graph_rows',0),target_graph_capacity_rows=counts.get('target_graph_capacity_rows',0),draft_graph_rows=counts.get('draft_graph_rows',0),
        target_graph_coverage=counts.get('target_graph_rows',0)/fast if fast else None,
        draft_graph_coverage=counts.get('draft_graph_rows',0)/draft_fast if draft_fast else None,scorer=None if quick else 'normalized exact match',bits=a.get('bits'),candidates=a.get('candidates') if target_accelerated else None,flash_probes=None))
    csvwrite(root/'answers.csv',[{k:v for k,v in r.items() if k not in ('output','token_ids')} for r in rows])

if __name__=='__main__':main()
