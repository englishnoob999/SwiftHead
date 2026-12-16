"""Dataset generation accuracy and E2E throughput with direct compact sampling.
Each method runs in a fresh process; outputs and per-route coverage are saved.
"""
from ..tile_selection import SELECTORS
import argparse, json, os, subprocess, sys, math
from pathlib import Path
from .common import dump, csvwrite
from .tasks import DATASETS, load_tasks, score
from .worker_lifecycle import run_eval_worker


from ..quantization import SUPPORTED_BITS, DEFAULT_BITS, DEFAULT_CANDIDATES
from ..refinement import REFINERS
from .live_draft import DEFAULT_DRAFT_CANDIDATES, DRAFT_METHODS, TARGET_METHODS

def speculative_config(value):
    try:
        config = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError('expected a vLLM speculative config JSON object') from exc
    if not isinstance(config,dict) or not config:
        raise argparse.ArgumentTypeError('expected a nonempty vLLM speculative config JSON object')
    return config

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dataset',choices=DATASETS,default='gsm8k');p.add_argument('--limit',type=int,default=200,help='0 = all rows')
    p.add_argument('--quick-bench',action='store_true',help='Fixed output length, no accuracy scoring, full-batch warmup only; intended for throughput screening')
    p.add_argument('--persistent-batches',type=int,nargs='+',help='Quick mode: reuse one model per method across these request counts')
    p.add_argument('--target-coarse-backend',choices=['packed','auto','humming','unified','compact'],default='packed')
    p.add_argument('--draft-coarse-backend',choices=['packed','auto','humming','unified','compact'],default='packed')
    p.add_argument('--target-head-graph',action='store_true',help='Independent bucketed target projection graph, including alongside model graphs')
    p.add_argument('--dataset-offline',action='store_true');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--methods',nargs='+',choices=['stock','swifthead','flashhead',*DRAFT_METHODS],default=['stock','swifthead'],
                   help='swifthead accelerates the target, swifthead-draft the drafter, swifthead-both both')
    p.add_argument('--bits',nargs='+',type=float,choices=SUPPORTED_BITS,default=[DEFAULT_BITS])
    p.add_argument('--candidates',type=int,default=DEFAULT_CANDIDATES);p.add_argument('--fit-iters',type=int,default=6)
    p.add_argument('--draft-bits',type=float,choices=SUPPORTED_BITS,default=2.)
    p.add_argument('--draft-candidates',type=int,default=DEFAULT_DRAFT_CANDIDATES)
    p.add_argument('--draft-refiner',choices=REFINERS+('auto',),default=None,help='Independent draft refiner; defaults to --refiner')
    p.add_argument('--draft-selector',choices=SELECTORS,default=None,
                   help='Independent draft selector; default inherits --selector; auto uses PyTorch in draft model graphs')
    p.add_argument('--require-draft-graph',action='store_true',help='Fail if an accelerated draft has no measured model-graph replay rows')
    p.add_argument('--selector',choices=SELECTORS,default='auto',help='auto: legacy heuristic; tune: shape-local selector timing; tune-local: include approximate tile-local routes');p.add_argument('--refiner',choices=REFINERS+('auto',),default='warp4')
    p.add_argument('--flash-probes',type=int,default=128);p.add_argument('--flash-cluster-size',type=int,default=16)
    p.add_argument('--cluster-iters',type=int,default=10);p.add_argument('--cluster-seed',type=int,default=1400000)
    p.add_argument('--cluster-cache',type=Path,default=Path('cache/flash_clusters'))
    p.add_argument('--temperature',type=float,default=0.);p.add_argument('--top-k',type=int,default=20);p.add_argument('--top-p',type=float,default=.95)
    p.add_argument('--batch-size',type=int,default=1,help='Concurrent requests (positive; capacity limited by vLLM and GPU)' );p.add_argument('--max-tokens',type=int,default=512)
    p.add_argument('--max-model-len',type=int,default=4096);p.add_argument('--gpu-memory-utilization',type=float,default=.8)
    p.add_argument('--quantization');p.add_argument('--warmup-tokens',type=int,default=16)
    p.add_argument('--compact-greedy',choices=('off','on','audit'),default='off',help='Compact standard greedy verification; audit also runs dense verifier on identical candidates')
    p.add_argument('--profile-head-stages',action='store_true',help='Diagnostic: bypass target head replay using same selected padded shape to time coarse/select/refine; requires target-head-graph')
    p.add_argument('--profile-live',action='store_true',help='Diagnostic CUDA event spans on actual worker calls (not a clean throughput run)')
    p.add_argument('--head-graph',action='store_true',help='Capture SwiftHead local projection during warmup; replay only captured shapes')
    p.add_argument('--head-autotune',action='store_true',help='Tune same-family coarse kernels and warp refiner on warmup shapes')
    p.add_argument('--disable-thinking',action='store_true',help='Disable Qwen3 thinking in the chat template for both methods')
    p.add_argument('--allow-model-graph',action='store_true',help='Experimental; default eager for both stock and accelerated methods')
    p.add_argument('--tensor-parallel-size',type=int,default=1)
    p.add_argument('--speculative-config',type=speculative_config,help='vLLM JSON configuration, applied to both stock and SwiftHead')
    p.add_argument('--plain-prompt',action='store_true',help='Do not apply model chat template')
    p.add_argument('--min-fast-coverage',type=float,default=.90,help='Minimum SwiftHead coverage for each accelerated head')
    return p


def main():
    p=parser();a=p.parse_args()
    if a.profile_head_stages:
        if not a.target_head_graph:p.error('--profile-head-stages requires --target-head-graph')
        a.profile_live=True
    if a.persistent_batches:
        if not a.quick_bench or a.head_graph:
            p.error('--persistent-batches requires quick mode without legacy --head-graph')
        if min(a.persistent_batches)<1:p.error('persistent batch sizes must be positive')
        if a.head_autotune and not a.target_head_graph:
            p.error('persistent autotune requires --target-head-graph (representative shapes)')
        a.persistent_batches=sorted(set(a.persistent_batches))
        a.batch_size=max(a.persistent_batches);a.limit=a.batch_size
    tp2_greedy = a.tensor_parallel_size==2 and a.temperature==0
    if (a.target_coarse_backend!='packed' or a.draft_coarse_backend!='packed' or a.refiner=='auto' or a.draft_refiner=='auto' or a.selector in ('tune','tune-local') or a.draft_selector in ('tune','tune-local')) and a.tensor_parallel_size!=1 and not tp2_greedy:
        p.error('experimental hybrid supports TP1 or greedy TP2')
    if a.target_head_graph and (a.head_graph or a.selector=='flash' or (a.tensor_parallel_size!=1 and not tp2_greedy)):
        p.error('--target-head-graph requires TP1 or greedy TP2, graph-safe selector and no legacy --head-graph')
    if a.batch_size<1:p.error('--batch-size must be positive')
    if not (a.limit>=0 and 1<=a.top_k<=a.candidates and math.isfinite(a.temperature) and a.temperature>=0 and 0<a.top_p<=1 and 0<=a.min_fast_coverage<=1 and min(a.max_tokens,a.warmup_tokens,a.fit_iters,a.flash_probes,a.flash_cluster_size,a.cluster_iters)>0 and a.max_model_len>a.max_tokens and 0<a.gpu_memory_utilization<=1):p.error('invalid evaluation settings')
    if 'flashhead' in a.methods:p.error('Legacy SIMT E2E is retired. Use the upstream FlashHead plugin with an official compatible model; see README. For the same checkpoint use scripts/compare_flashhead_official.sh (kernel-only comparison).')
    if a.head_graph and a.allow_model_graph:p.error('--head-graph requires eager model execution; independent head graph only')
    if a.head_graph and a.selector=='flash':p.error('--head-graph currently supports individual and radix selectors only')
    if a.tensor_parallel_size<1:p.error('--tensor-parallel-size must be positive')
    if a.draft_candidates<1:p.error('--draft-candidates must be positive')
    if any(method in DRAFT_METHODS for method in a.methods):
        cfg=a.speculative_config or {}
        if cfg.get('method') not in ('draft_model','eagle3') or not cfg.get('model') or cfg.get('draft_sample_method','greedy')!='greedy':
            p.error('SwiftHead drafting requires --speculative-config with method=draft_model or eagle3, a model and greedy proposals')
        if cfg.get('method')=='eagle3' and ((a.tensor_parallel_size!=1 and not tp2_greedy) or cfg.get('use_local_argmax_reduction',False)):
            p.error('SwiftHead EAGLE3 draft requires TP1 or greedy TP2 and use_local_argmax_reduction=false')
        if a.allow_model_graph and a.tensor_parallel_size != 1 and not tp2_greedy:
            p.error('experimental SwiftHead draft model graph requires TP1 or greedy TP2')
        if (a.allow_model_graph or a.head_graph) and (a.draft_selector or a.selector)=='flash':
            p.error('draft graph requires --draft-selector auto or individual (or radix)')
    if a.require_draft_graph and (not a.allow_model_graph or not any(m in DRAFT_METHODS for m in a.methods)):
        p.error('--require-draft-graph requires model graphs and an accelerated draft method')
    if any(method in (*TARGET_METHODS,*DRAFT_METHODS) for method in a.methods) and a.speculative_config:
        cfg=a.speculative_config
        if cfg.get('rejection_sample_method','standard')!='standard' or cfg.get('enable_adaptive_verification'):
            p.error('SwiftHead requires standard target verification without adaptive verification')
    if a.out.exists():p.error('choose a new --out; existing results are not overwritten')
    if a.dataset_offline:
        os.environ['HF_DATASETS_OFFLINE']='1';os.environ['HF_HUB_OFFLINE']='1'
    from ..assets import resolve_model,load_model
    model=resolve_model(a.model)
    if a.speculative_config and a.speculative_config.get('method') in ('draft_model','eagle3') and a.speculative_config.get('model'):
        a.speculative_config=dict(a.speculative_config,model=str(resolve_model(a.speculative_config['model'])))
    a.out=a.out.absolute();a.out.mkdir(parents=True)
    settings={k:str(v.absolute()) if isinstance(v,Path) else v for k,v in vars(a).items()};settings['model']=str(model)
    settings['cluster_cache']=str(a.cluster_cache.absolute())
    from .graph_plan import bucket_sizes
    if a.allow_model_graph:
        settings['capture_request_sizes']=bucket_sizes(a.batch_size)
    if a.target_head_graph:
        n=(a.speculative_config or {}).get('num_speculative_tokens',0)
        settings['target_graph_sizes']=bucket_sizes(a.batch_size*(1+n))
    dump(a.out/'settings.json',settings)
    dump(a.out/'manifest.json',dict(complete=False,methods=[],note='Dataset used for evaluation only.'))
    tasks=load_tasks(a.dataset,a.limit,a.seed,a.dataset_offline)
    if not tasks:raise RuntimeError('empty dataset')
    if a.quick_bench and len(tasks)<a.batch_size:
        raise RuntimeError('quick benchmark needs at least batch-size tasks; increase --limit or reduce batch size')
    dump(a.out/'tasks.json',tasks)
    jobs=[]
    if 'stock' in a.methods:jobs.append(('stock',dict(method='stock')))
    if 'swifthead-draft' in a.methods:
        jobs.append(('swifthead-draft',dict(method='swifthead-draft')))
    target_methods=[method for method in TARGET_METHODS if method in a.methods]
    if target_methods:
        meta=None
        if a.tensor_parallel_size==1:
            w,meta=load_model(model,'cpu');del w
        for bits in dict.fromkeys(a.bits):
            cfg=dict(bits=bits)
            if meta and meta['n']==meta['vocab']:
                asset=Path(f'cache/assets/{meta["sha256_fp16"][:16]}_{bits:g}bit_i{a.fit_iters}.pt').absolute()
                if not asset.exists():subprocess.run([sys.executable,'-m','swifthead.assets','--model',str(model),'--bits',str(bits),'--out',str(asset),'--iters',str(a.fit_iters)],check=True)
                cfg['asset']=str(asset)
            jobs.extend((f'{method}_{bits:g}',dict(cfg,method=method)) for method in target_methods)
    if a.persistent_batches:
        return persistent_jobs(a,settings,tasks,jobs)
    rows=[]; errors=[]
    for name,cfg in jobs:
        root=a.out/name;root.mkdir();config={**settings,**cfg,'root':str(root),'tasks':str(a.out/'tasks.json')};dump(root/'config.json',config)
        print('[swifthead evaluate]',name,flush=True)
        rc=run_eval_worker(root/'config.json')
        if rc or not (root/'summary.json').is_file():errors.append(dict(method=name,returncode=rc));dump(a.out/'errors.json',errors);continue
        row=json.loads((root/'summary.json').read_text());rows.append(dict(label=name,**row))
        if rows[0]['label']=='stock' and a.quick_bench:
            rows[-1].update(output_tok_s_ratio=row['output_tok_s']/rows[0]['output_tok_s'])
        if rows[0]['label']=='stock' and not a.quick_bench:
            stock=rows[0];gold_rows={r['index']:r for r in json.loads((a.out/'stock'/'responses.json').read_text())}
            pred_rows={r['index']:r for r in json.loads((root/'responses.json').read_text())}
            gold={i:r['correct'] for i,r in gold_rows.items()}
            pred={i:r['correct'] for i,r in pred_rows.items()}
            if set(gold)!=set(pred):raise RuntimeError('unpaired task results')
            rows[-1].update(accuracy_delta_pp=100*(row['accuracy']-stock['accuracy']),
                            output_tok_s_ratio=row['output_tok_s']/stock['output_tok_s'],
                            correct_only_accelerated=sum(pred[i] and not gold[i] for i in gold),
                            correct_only_stock=sum(gold[i] and not pred[i] for i in gold),
                            exact_token_sequences=sum(gold_rows[i]['token_ids']==pred_rows[i]['token_ids'] for i in gold),
                            exact_token_sequence_rate=sum(gold_rows[i]['token_ids']==pred_rows[i]['token_ids'] for i in gold)/len(gold))
        csvwrite(a.out/'accuracy.csv',rows)
        dump(a.out/'manifest.json',dict(complete=False,methods=[r['label'] for r in rows],errors=errors))
    dump(a.out/'errors.json',errors);dump(a.out/'manifest.json',dict(complete=not errors and len(rows)==len(jobs),methods=[r['label'] for r in rows],errors=errors,
         note=('Quick fixed-length throughput screening; accuracy not measured.' if a.quick_bench else 'Generated task answers; simple normalized exact match, not official benchmark scorer. Dataset is evaluation-only.')))
    if errors:raise SystemExit(1)
    for r in rows:print(r['label'],('accuracy=not measured' if a.quick_bench else f"accuracy={100*r['accuracy']:.2f}%"),f"output_tok/s={r['output_tok_s']:.2f}",
                        f"target_coverage={r['decode_compact_coverage']}",f"draft_coverage={r['draft_head_coverage']}")

def persistent_jobs(a,settings,tasks,jobs):
    """Each method owns one worker and one model, even across batch sizes."""
    batches=a.persistent_batches; errors=[]
    for size in batches:
        d=a.out/f'm{size}';d.mkdir();dump(d/'tasks.json',tasks[:size])
        dump(d/'manifest.json',dict(complete=False,methods=[]))
    for name,cfg in jobs:
        root=a.out/name;root.mkdir()
        config={**settings,**cfg,'root':str(root),'tasks':str(a.out/'tasks.json')}
        dump(root/'config.json',config)
        print('[swifthead persistent]',name,batches,flush=True)
        rc=run_eval_worker(root/'config.json')
        if rc:errors.append(dict(method=name,returncode=rc))
        for size in batches:
            src=root/f'm{size}';dst=a.out/f'm{size}'/name
            if (src/'summary.json').is_file():
                # Relative symlink retains the original worker's result/config layout.
                dst.symlink_to(Path('..')/name/f'm{size}',target_is_directory=True)
            else:errors.append(dict(method=name,batch_size=size,returncode=rc))
    for size in batches:
        d=a.out/f'm{size}';rows=[]
        for name,_ in jobs:
            p=d/name/'summary.json'
            if p.is_file():rows.append(dict(label=name,**json.loads(p.read_text())))
        if rows and rows[0]['label']=='stock':
            for row in rows:row['output_tok_s_ratio']=row['output_tok_s']/rows[0]['output_tok_s']
        csvwrite(d/'accuracy.csv',rows)
        missing=[name for name,_ in jobs if not (d/name/'summary.json').is_file()]
        dump(d/'manifest.json',dict(complete=not missing,methods=[r['label'] for r in rows],missing=missing))
    dump(a.out/'errors.json',errors)
    dump(a.out/'manifest.json',dict(complete=not errors,methods=[n for n,_ in jobs],batches=batches,errors=errors,
         note='Persistent fixed-length throughput; each method uses a single loaded model; accuracy not measured.'))
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
