"""Matched end-to-end benchmark on an upstream FlashHead checkpoint.
Greedy, TP1, one request at a time, same V1 runner; no upstream changes.
"""
import argparse, importlib.metadata as md, json, os, subprocess, sys
from pathlib import Path
from .common import dump, csvwrite, sha

MODEL='embedl/Qwen3-1.7B-FlashHead-W4A16'
from ..quantization import SUPPORTED_BITS as BITS

def config_assets(model):
    cfg=json.loads((model/'config.json').read_text())
    cache=cfg.get('flash_head_cache_dir')
    if not cache or not isinstance(cache,str):raise ValueError('official checkpoint must declare flash_head_cache_dir')
    asset=model/cache/'clustering_cache.safetensors'
    if not asset.is_file():raise FileNotFoundError(f'Official clustering asset missing: {asset}. Download the entire official checkpoint.')
    if not any(x.startswith('FlashHead') for x in cfg.get('architectures',[])):raise ValueError('Expected FlashHead architecture in official model config')
    return cfg,asset

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default=MODEL);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['speed','dataset'],default='speed')
    p.add_argument('--methods',nargs='+',choices=['stock','swifthead','flashhead'],default=['stock','swifthead','flashhead'])
    p.add_argument('--bits',nargs='+',type=float,choices=BITS,default=[1.25]);p.add_argument('--candidates',type=int,default=2048)
    p.add_argument('--dataset',choices=['gsm8k','math500','mmlu-pro'],default='gsm8k');p.add_argument('--limit',type=int,default=16)
    p.add_argument('--dataset-offline',action='store_true');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-tokens',type=int,default=128);p.add_argument('--max-model-len',type=int,default=4096)
    p.add_argument('--gpu-memory-utilization',type=float,default=.75);p.add_argument('--warmup-tokens',type=int,default=16)
    p.add_argument('--fit-iters',type=int,default=6);p.add_argument('--repeats',type=int,default=1)
    return p

def main():
    p=parser();a=p.parse_args()
    if a.limit<0 or min(a.candidates,a.max_tokens,a.warmup_tokens,a.fit_iters,a.repeats)<1 or a.warmup_tokens<2 or a.max_model_len<=max(a.max_tokens,a.warmup_tokens) or not 0<a.gpu_memory_utilization<=1:p.error('invalid settings')
    if a.out.exists():p.error('choose a fresh output directory')
    if a.dataset_offline:
        os.environ.update(HF_DATASETS_OFFLINE='1',HF_HUB_OFFLINE='1')
    from ..assets import resolve_model
    from .prompts import prompt_bank
    from .tasks import load_tasks
    model=resolve_model(a.model);cfg,asset=config_assets(model)
    # Do not require a custom cluster or modify the official checkpoint.
    ep=[e for e in md.entry_points(group='vllm.general_plugins') if e.name=='flash_head' and e.value=='flash_head:register']
    if len(ep)!=1:p.error('Install upstream flash-head first using scripts/install_official_flashhead.sh')
    dist=md.distribution('flash-head');direct=dist.read_text('direct_url.json')
    if a.mode=='dataset':tasks=load_tasks(a.dataset,a.limit,a.seed,a.dataset_offline)
    else:
        bank=prompt_bank();tasks=[dict(index=i,prompt=t) for i,t in enumerate(bank[:a.limit or len(bank)])]
    if not tasks:p.error('no evaluation inputs')
    a.out=a.out.absolute();a.out.mkdir(parents=True)
    settings={**vars(a),'out':str(a.out),'model':str(model),'model_id':a.model,'dtype':'bfloat16','runner':'V1','temperature':0.,'batch_size':1,'official_asset_sha256':sha(asset),'model_config_sha256':sha(model/'config.json'),'official_n_probes_config':cfg.get('n_probes'),'flash_head_version':dist.version,'flash_head_install':json.loads(direct) if direct else None,'vllm_version':md.version('vllm')}
    dump(a.out/'settings.json',settings);dump(a.out/'tasks.json',tasks)
    jobs=[]
    for method in dict.fromkeys(a.methods):
        if method=='swifthead':jobs.extend((f'swifthead_{b:g}',method,b) for b in dict.fromkeys(a.bits))
        else:jobs.append((method,method,None))
    rows=[];errors=[]
    dump(a.out/'manifest.json',dict(complete=False,methods=[],errors=[]))
    # Same GPU and one fresh process for every trial, never concurrently.
    for repeat in range(a.repeats):
        # Rotate order to reduce systematic thermal/order bias.
        order=jobs[repeat%len(jobs):]+jobs[:repeat%len(jobs)]
        for label,method,bits in order:
            root=a.out/f'{label}_r{repeat}';root.mkdir()
            config={**settings,'method':method,'bits':bits,'root':str(root),'tasks':str(a.out/'tasks.json'),'repeat':repeat}
            dump(root/'config.json',config)
            print('[official match]',root.name,flush=True)
            with (root/'run.log').open('w') as log:
                rc=subprocess.run([sys.executable,'-u','-m','swifthead.benchmarks.official_worker',str(root/'config.json')],stdout=log,stderr=subprocess.STDOUT).returncode
            if rc or not (root/'summary.json').is_file():
                errors.append(dict(label=label,repeat=repeat,returncode=rc,log=str(root/'run.log')));print('FAILED:',root/'run.log',flush=True)
            else:rows.append(dict(label=label,repeat=repeat,**json.loads((root/'summary.json').read_text())))
            for row in rows:
                stock=next((r for r in rows if r['label']=='stock' and r['repeat']==row['repeat']),None)
                if stock:
                    refs=json.loads((a.out/f"stock_r{row['repeat']}"/'responses.json').read_text())
                    outs=json.loads((a.out/f"{row['label']}_r{row['repeat']}"/'responses.json').read_text())
                    if [(r['index'],r['prompt_ids_sha256']) for r in refs]!=[(r['index'],r['prompt_ids_sha256']) for r in outs]:raise RuntimeError('prompt token identities differ between methods')
                    row['exact_sequence_rate']=sum(x['token_ids']==y['token_ids'] for x,y in zip(refs,outs))/len(refs)
                    row['speedup']=row['output_tok_s']/stock['output_tok_s']
                    if a.mode=='dataset':row['accuracy_delta_pp']=100*(row['accuracy']-stock['accuracy'])
            csvwrite(a.out/'comparison.csv',rows)
            dump(a.out/'manifest.json',dict(complete=False,methods=[r['label'] for r in rows],errors=errors))
    dump(a.out/'manifest.json',dict(complete=not errors and len(rows)==len(jobs)*a.repeats,methods=[r['label'] for r in rows],errors=errors))
    for row in rows:print(row['label'],row['repeat'],f"{row['output_tok_s']:.2f} tok/s",flush=True)
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
