"""Isolated CUDA Graph comparisons of SwiftHead and upstream FlashHead."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from .common import dump,csvwrite,sampling_specs,pareto


from ..quantization import SUPPORTED_BITS, DEFAULT_BITS

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,help='local snapshot directory or cached HF repo ID')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--capture',type=Path,help='Optional existing capture; default creates synthetic inputs')
    p.add_argument('--bits',type=float,choices=SUPPORTED_BITS,default=DEFAULT_BITS)
    p.add_argument('--mixed-asset',type=Path,default=None)
    p.add_argument('--importance',choices=['uniform','rmsnorm'],default='uniform',help='Offline fitting: uniform or final RMSNorm scale squared')
    p.add_argument('--loss-p',type=int,choices=[2,3,4],default=2)
    p.add_argument('--norm-q',type=int,choices=range(5),default=2)
    p.add_argument('--alloc-q',type=int,choices=range(5),default=None)
    p.add_argument('--dispatch-plan',type=Path,help='use sample_k of v133 for head output; default 20')
    p.add_argument('--top-k',type=int,default=None,help='output Top-k; 1 = greedy head; defaults to dispatch sample_k or 20')
    p.add_argument('--batch-sizes',nargs='+',type=int,default=[1,2,4,8,16])
    p.add_argument('--methods',nargs='+',choices=['mixed','flashhead','native_int4'],default=['mixed','flashhead'])
    p.add_argument('--families',nargs='+',choices=['pop','mma','lut'],default=None)
    p.add_argument('--candidates',nargs='+',type=int,default=[128,256,512,1024,2048])
    p.add_argument('--selectors',nargs='+',choices=['flash','radix','individual'],default=['individual'])
    p.add_argument('--refiners',nargs='+',choices=['warp4','warp8','tiled'],default=['warp4','warp8','tiled'])
    p.add_argument('--coarse-shortlist',type=int,default=1)
    p.add_argument('--flash-precisions',nargs='+',choices=['fp16','int4'],default=['fp16'])
    p.add_argument('--flash-backends',nargs='+',choices=['official'],default=['official'],help='Official upstream sparse-logits kernel only; custom clustering and common sampler remain')
    p.add_argument('--flash-probes',nargs='+',type=int,default=[64,128,256,512])
    p.add_argument('--flashhead-repo',type=Path,default=Path('third_party/flash-head'))
    p.add_argument('--flash-cluster-asset',type=Path)
    p.add_argument('--cluster-cache',type=Path,default=Path('cache/flash_clusters'))
    p.add_argument('--flash-cluster-size',type=int,default=16)
    p.add_argument('--cluster-iters',type=int,default=10)
    p.add_argument('--cluster-seed',type=int,default=1400000)
    p.add_argument('--train-batches',type=int,default=8);p.add_argument('--holdout-batches',type=int,default=64)
    p.add_argument('--iters',type=int,default=16);p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--operation',choices=['sample','head'],default='sample',help='sample: compact head + sampler; head: legacy head-only ablation')
    p.add_argument('--seed',type=int,default=1420000)
    p.add_argument('--sampling',nargs='+',default=None,help='temperature:top_k:top_p; one timed spec in sample mode, multiple quality specs in head mode')
    p.add_argument('--fit-iters',type=int,default=6)
    p.add_argument('--speed-only',action='store_true',help='Skip untimed distribution metrics; retain numerical smoke checks')
    p.add_argument('--resume',action='store_true')
    return p


def main():
    p=parser();a=p.parse_args()
    if a.alloc_q is None:a.alloc_q=a.norm_q
    if a.importance=='uniform' and (a.norm_q!=2 or a.alloc_q!=2):p.error('use --importance rmsnorm for exponent controls')
    from ..assets import resolve_model
    try:
        a.model=resolve_model(a.model)
    except (FileNotFoundError, ValueError) as exc:
        p.error(str(exc))
    print(f"[swifthead] model snapshot: {a.model}", flush=True)
    if a.capture is None:
        from .prepare_capture import prepare
        a.capture=prepare(a.model,'synthetic');a.speed_only=True
    if not (a.capture/'manifest.json').is_file() or not (a.capture/'head_meta.json').is_file():
        p.error(f"invalid capture root: {a.capture} (manifest.json and head_meta.json required)")
    if a.mixed_asset is None:
        meta=json.loads((a.capture/'head_meta.json').read_text())
        suffix=''
        if a.importance=='rmsnorm' and 'mixed' in a.methods:
            from ..assets import load_norm_importance
            _,norm_sha=load_norm_importance(a.model,meta['k'],'cpu')
            suffix=f'_rmsnorm_{norm_sha[:16]}'
        if (a.loss_p,a.norm_q,a.alloc_q)!=(2,2,2):suffix+=f'_p{a.loss_p}_q{a.norm_q}_a{a.alloc_q}'
        a.mixed_asset=Path(f"cache/assets/{meta['sha256_fp16'][:16]}_{a.bits:g}bit_i{a.fit_iters}{suffix}.pt")
    if a.families is None:a.families=['pop','mma']
    if a.dispatch_plan:
        settings=json.loads(a.dispatch_plan.read_text())['settings'];k=int(settings['sample_k']);temp=settings['temperature'];top_p=settings['top_p']
    else:k,temp,top_p=20,.6,.95
    if a.top_k is None:a.top_k=k
    if a.sampling is None:a.sampling=[f'{temp}:{k}:{top_p}'] if a.operation=='sample' else list(dict.fromkeys([f'{temp}:{k}:{top_p}','0.7:0:0.95','1:0:1']))
    try:
        specs=sampling_specs(a.sampling)
        if a.operation=='sample' and len(specs)!=1:raise ValueError('sample mode requires exactly one sampling spec per run')
        if a.operation=='sample' and 'mixed' in a.methods and max(a.top_k,specs[0][1])>min(a.candidates):raise ValueError('candidate budget must cover output and sampling top-k')
        if a.operation=='sample' and 'native_int4' in a.methods and max(a.top_k,specs[0][1])>min(a.candidates):raise ValueError('candidate budget must cover output and sampling top-k')
        if a.operation=='sample' and 'flashhead' in a.methods and max(a.top_k,specs[0][1])>min(a.flash_probes)*a.flash_cluster_size:raise ValueError('FlashHead candidate budget too small')
    except ValueError as e:p.error(str(e))
    if not all(1<=m<=16 for m in a.batch_sizes) or min([a.top_k,a.coarse_shortlist,a.flash_cluster_size,a.cluster_iters,a.train_batches,a.holdout_batches,a.iters,a.rounds,a.fit_iters,*a.candidates,*a.flash_probes])<1:p.error('invalid count/geometry')
    for key in ('batch_sizes','methods','families','candidates','selectors','refiners','flash_precisions','flash_backends','flash_probes'):
        setattr(a,key,list(dict.fromkeys(getattr(a,key))))
    if 'flashhead' in a.methods and 'official' in a.flash_backends and not(a.flashhead_repo/'src/flash_head/fused.py').is_file():p.error('FlashHead source missing; run scripts/fetch_flashhead.sh')
    # Same options and same input metadata for resume; actual model/asset hash checked by workers.
    from .common import sha
    s={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items() if k!='resume'}
    s['capture_manifest_sha']=sha(a.capture/'manifest.json');s['capture_meta_sha']=sha(a.capture/'head_meta.json')
    manifest=json.loads((a.capture/'manifest.json').read_text())
    if not manifest.get('complete'):p.error('capture is incomplete')
    s['capture_kind']=manifest.get('kind','legacy')
    s['capture_part_shas']={name:sha(a.capture/name) for name in manifest['files']}
    if a.dispatch_plan:s['dispatch_sha']=sha(a.dispatch_plan)
    if 'mixed' in a.methods and not a.mixed_asset.exists():
        cmd=[sys.executable,'-u','-m','swifthead.assets','--bits',str(a.bits),'--model',str(a.model),'--out',str(a.mixed_asset),'--iters',str(a.fit_iters),'--importance',a.importance,'--loss-p',str(a.loss_p),'--norm-q',str(a.norm_q),'--alloc-q',str(a.alloc_q)]
        print('[swifthead] build weight-only SwiftHead asset',flush=True);subprocess.run(cmd,check=True)
    if 'mixed' in a.methods:
        # Do not accidentally compare a uniform asset labelled as RMSNorm.
        import torch
        asset=torch.load(a.mixed_asset,map_location='cpu',weights_only=True)
        cal=asset.get('calibration',{});at=asset['attrs']
        if cal.get('importance','uniform')!=a.importance or sum(k*b for k,b in zip(at['ks'],at['bs']))/at['k']!=a.bits:
            p.error('mixed asset bit width / importance mismatch')
        if (cal.get('loss_p',2),cal.get('norm_q',2),cal.get('alloc_q',2))!=(a.loss_p,a.norm_q,a.alloc_q):p.error('mixed asset objective mismatch')
        if cal.get('iters')!=a.fit_iters:p.error('mixed asset fit iterations mismatch')
        if a.importance=='rmsnorm':
            from ..assets import load_norm_importance
            _,norm_sha=load_norm_importance(a.model,at['k'],'cpu')
            if cal.get('norm_sha256')!=norm_sha:p.error('mixed asset final norm hash mismatch')
        del asset
        s['mixed_asset_sha']=sha(a.mixed_asset)
    if 'flashhead' in a.methods:
        if 'official' in a.flash_backends:
            s['flash_upstream_sha']=sha(a.flashhead_repo/'src/flash_head/fused.py')
            s['flash_comparison_scope']='upstream_sparse_kernel_custom_clustering_common_sampler'
            s['flash_upstream_commit']=subprocess.check_output(['git','-C',str(a.flashhead_repo),'rev-parse','HEAD'],text=True).strip()
        if a.flash_cluster_asset:s['flash_cluster_asset_sha']=sha(a.flash_cluster_asset)
    if a.out.exists():
        if not a.resume or not (a.out/'settings.json').is_file() or json.loads((a.out/'settings.json').read_text())!=s:p.error('existing output: use --resume with identical settings or new --out')
    else:a.out.mkdir(parents=True);dump(a.out/'settings.json',s)
    jobs=[]
    for m in sorted(a.batch_sizes):
        if 'mixed' in a.methods:jobs.extend((m,'mixed_'+f) for f in a.families)
        if 'native_int4' in a.methods:jobs.append((m,'native_int4'))
        if 'flashhead' in a.methods:jobs.extend((m,'flash_'+f) for f in a.flash_precisions)
    results=[];quality=[];errors=[];trials=[];coarse=[];complete_jobs=[]
    def flush():
        for name,z in [('comparison.csv',results),('quality.csv',quality),('pareto.csv',pareto(results,quality)),('train.csv',trials),('coarse_train.csv',coarse)]:csvwrite(a.out/name,z)
        dump(a.out/'errors.json',errors);dump(a.out/'manifest.json',dict(complete=len(complete_jobs)==len(jobs),all_requested_success=len(complete_jobs)==len(jobs) and not errors,completed_jobs=complete_jobs,requested_jobs=len(jobs),errors=len(errors),capture_kind=s['capture_kind'],speed_only=a.speed_only))
    def finished(path):
        try:
            manifest=json.loads((path/'manifest.json').read_text());return manifest.get('complete') is True and manifest.get('settings')==s and all((path/f).is_file() for f in ('comparison.csv','quality.csv','train.csv','coarse_train.csv','errors.json'))
        except (OSError,ValueError):return False
    # Workers write typed data to CSV; normalise types for Pareto analysis.
    import csv
    def read_rows(path):
        if not path.is_file():return []
        with path.open() as f:rows=list(csv.DictReader(f))
        for r in rows:
            for k,v in list(r.items()):
                if k in ('label','job','method','phase','status','config','route','selector','refiner','precision','backend'):continue
                if not v:continue
                try:r[k]=int(v)
                except ValueError:
                    try:r[k]=float(v)
                    except ValueError:pass
        return rows
    for m,job in jobs:
        name=f'm{m}_{job}';target=a.out/name
        if not(a.resume and finished(target) and json.loads((target/'manifest.json').read_text()).get('all_requested_success') is True):
            if target.exists():target.rename(target.with_name(name+f'.partial_{time.time_ns()}'))
            cmd=[sys.executable,'-u','-m','swifthead.benchmarks.worker','--settings',str(a.out/'settings.json'),'--m',str(m),'--job',job,'--out',str(target)]
            print('[swifthead launcher]',name,flush=True);rc=subprocess.run(cmd).returncode
            if rc or not finished(target):
                errors.append(dict(job=name,returncode=rc,error='worker incomplete; see its files'));flush();continue
        complete_jobs.append(name)
        for fname,dest in [('comparison.csv',results),('quality.csv',quality),('train.csv',trials),('coarse_train.csv',coarse)]:dest.extend(read_rows(target/fname))
        errors.extend(dict(job=name,**r) for r in json.loads((target/'errors.json').read_text()))
        flush()
    print('[swifthead] done:',a.out,'completed',len(complete_jobs),'/',len(jobs),'errors',len(errors),flush=True)
    if errors:sys.exit(1)

if __name__=='__main__':main()
