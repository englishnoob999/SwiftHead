"""Isolated Humming writer experiment. Dense controls and compact JIT workers.
Run the parent command; workers are internal and intentionally not vLLM routes.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from ..humming_epilogue import (GEOMETRIES, compact_columns, dense_key_digest,
    find_source, key_digest, merge_keys, prepare_copy)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--m',type=int,nargs='+',default=[1,16,32,64,128,256,512,1024])
    p.add_argument('--bits',type=int,choices=[1,2,3],default=2)
    p.add_argument('--candidates',type=int,default=128)
    p.add_argument('--width',type=int,nargs='+',choices=[32,64],default=[32,64])
    p.add_argument('--local',type=int,nargs='+',choices=[1,2,4],default=[1,2,4])
    p.add_argument('--selector',nargs='+',choices=['individual','radix'],default=['individual','radix'])
    p.add_argument('--refiner',default='warp4');p.add_argument('--mode',choices=['graph','eager'],default='graph')
    p.add_argument('--hidden',type=Path);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--fit-iters',type=int,default=6);p.add_argument('--repeats',type=int,default=5);p.add_argument('--trials',type=int,default=3)
    p.add_argument('--dense-abi',action='store_true',help='Keep stock allocation ABI; physically write only compact prefix')
    p.add_argument('--worker',choices=['dense','compact'],help=argparse.SUPPRESS)
    p.add_argument('--variant-width',type=int,help=argparse.SUPPRESS);p.add_argument('--variant-local',type=int,help=argparse.SUPPRESS)
    return p


def _hash_head(h):
    import torch
    digest=hashlib.sha256()
    for t in (h.packed,h.scales,h.beta,h.indices):
        digest.update(t.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def _config(layer,m,device):
    from humming.tune import get_heuristics_config
    if 'shape_m' not in inspect.signature(get_heuristics_config).parameters:
        raise RuntimeError('unsupported Humming tuning API: shape_m missing')
    cfg=get_heuristics_config(layer.humming_config,shape_m=m,device=device)
    if not isinstance(cfg,dict) or 'block_shape' not in cfg or 'warp_shape' not in cfg:
        raise RuntimeError('unsupported Humming tuning config: '+repr(cfg))
    cfg=dict(cfg);cfg.update(use_stream_k=False,use_tma=False,use_tma_c=False)
    if cfg.get('use_pdl'):cfg['use_pdl']=False
    if any(v for k,v in cfg.items() if k.startswith('use_tma_')):
        raise RuntimeError('unexpected TMA tuning on SM89')
    if cfg.get('mma_type','mma')!='mma':raise RuntimeError('only SM89 MMA supported')
    return json.loads(json.dumps(cfg))


def _worker(a):
    import torch
    from importlib.metadata import version,PackageNotFoundError
    import humming
    from ..head import SwiftHead
    from ..selection import candidate_ids,compact_rescore
    from ..refinement import REFINERS
    from .profile_selector import load_selector_weight,checked,overlap,graph_audit
    from .profile_humming import Projection
    from .profile_cascade import quality
    from .profile_large_m import graph_us
    from .live_runtime import timed,greedy_token
    from .common import dump,csvwrite
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    dev=torch.device('cuda',torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev)!=(8,9):raise RuntimeError('initial compact epilogue only supports SM89')
    if a.refiner not in REFINERS:raise ValueError('unsupported refiner')
    if a.worker=='compact':
        geom=(a.variant_width,a.variant_local)
        if geom not in GEOMETRIES:raise ValueError('bad worker geometry')
        root=a.out/f'w{geom[0]}-l{geom[1]}'
        manifest=json.loads((root/'source'/'manifest.json').read_text())
        if Path(humming.__file__).resolve().parent != Path(manifest['package']):raise RuntimeError('isolated source import failed; do not run')
        if manifest['compact_abi']==a.dense_abi or (manifest['width'],manifest['local'])!=geom:raise RuntimeError('isolated source geometry mismatch')
        base=json.loads((a.out/'dense'/'reference.json').read_text())
    else:
        root=a.out/'dense';root.mkdir()
        geom=None;base=None
    try:ver=version('humming-kernels')
    except PackageNotFoundError:ver='unknown'
    with torch.inference_mode():
        torch.manual_seed(a.seed)
        w,model,key=load_selector_weight(a.model,dev)
        h=SwiftHead(w,bits=a.bits,iters=a.fit_iters);n=h.n;k=a.candidates
        if len(h.ks)!=1:raise RuntimeError('multiple projection parts require sum before top-k')
        if k>n:raise ValueError('K exceeds vocab')
        geoms=[(ww,ll) for ww in a.width for ll in a.local]
        for ww,ll in geoms:
            if compact_columns(n,ww,ll)<k:raise ValueError('not enough tile candidates')
        if a.hidden:
            xall=torch.load(a.hidden,map_location='cpu',weights_only=True)
            if isinstance(xall,dict):xall=xall['hidden']
            if xall.ndim!=2 or xall.shape[1]!=h.k or len(xall)<max(a.m):raise ValueError('bad hidden shape')
            xall=xall[:max(a.m)].to(dev,dtype=torch.float16).contiguous()
        else:xall=torch.randn((max(a.m),h.k),device=dev,dtype=torch.float16,generator=torch.Generator(device=dev).manual_seed(a.seed))
        if not bool(torch.isfinite(xall).all()):raise ValueError('nonfinite hidden')
        meta=dict(model_snapshot=model,weight_key=key,vocab=n,hidden_size=h.k,seed=a.seed,bits=a.bits,fit_iters=a.fit_iters,candidates=k,
                  hidden_sha=key_digest(xall),head_sha=_hash_head(h),humming_version=ver,torch_version=str(torch.__version__),device=torch.cuda.get_device_name(dev),
                  mode=a.mode,refiner=a.refiner,synthetic=a.hidden is None)
        if base is not None and meta!=base['meta']:raise RuntimeError('dense/compact input or quantized weights differ')
        dump(root/'settings.json',dict(meta,worker=a.worker,geometry=geom,dense_abi=a.dense_abi,source=str(humming.__file__)))
        proj=Projection(h,'fp8','wide')
        if len(proj.parts)!=1:raise RuntimeError('single part required')
        layer=proj.parts[0][0]
        timer=lambda f:graph_us(f,dev,a.repeats,a.trials) if a.mode=='graph' else timed(f,dev,repeats=a.repeats,trials=a.trials)
        rows=[];refs={};ref_ids={}
        if base is not None:ref_ids=torch.load(a.out/'dense'/'ids.pt',map_location='cpu',weights_only=True)
        else:print('Humming dense preflight:',proj.verify(h,xall[:4]),flush=True)
        for m in sorted(set(a.m)):
            x=xall[:m];cfg=_config(layer,m,dev)
            if base is not None and cfg!=base['shapes'][str(m)]['tuning_config']:raise RuntimeError('matched tuning differs')
            ref= torch.nn.functional.linear(x,w)
            native_us=timer(lambda:torch.nn.functional.linear(x,w));native_top=ref.topk(min(100,n),dim=-1).indices;win=ref.argmax(-1);del ref
            def matched_dense(z):
                q,s=proj.convert(z)[0]
                return layer(q,input_scale=s,tuning_config=cfg)
            if base is None:
                q=matched_dense(x)
                if q.shape!=(m,n) or q.dtype!=torch.float16 or not bool(torch.isfinite(q).all()):raise RuntimeError('bad dense control')
                initial=checked(candidate_ids(q,k,n,'individual'),n,k)
                ref_ids[str(m)]=initial.cpu()
                local_hashes={f'{ww}/{ll}':[dense_key_digest(q,ww,ll)] for ww,ll in geoms};del q
                q=matched_dense(-x)
                if not bool(torch.isfinite(q).all()):raise RuntimeError('bad dense control on changed input')
                for ww,ll in geoms:local_hashes[f'{ww}/{ll}'].append(dense_key_digest(q,ww,ll))
                del q
                refs[str(m)]=dict(tuning_config=cfg,local_hashes=local_hashes)
            else:initial=ref_ids[str(m)].to(dev)
            def record(family,label,coarse,select,write_bytes,alloc_bytes,*,audit=None):
                ids=checked(select(x),n,k);vals=compact_rescore(x,w,ids,a.refiner)
                if not bool(torch.isfinite(vals).all()):raise RuntimeError('bad refinement')
                metrics=quality(ids,vals,native_top,initial,win)
                ga=graph_audit(select,x,n,k) if a.mode=='graph' else None
                # Different-input graph integrity is an implementation check; ties in
                # global topk may differ. Record overlap rather than quality veto.
                cu=timer(lambda:coarse(x));cs=timer(lambda:select(x))
                def full():
                    ii=select(x);return compact_rescore(x,w,ii,a.refiner),ii
                head=timer(full)
                row=dict(m=m,k=k,family=family,method=label,mode=a.mode,refiner=a.refiner,
                         coarse_us=cu,coarse_select_us=cs,head_us=head,native_us=native_us,head_x=native_us/head,
                         greedy_us=timer(lambda:greedy_token(*full())),global_overlap=overlap(initial,ids),graph_set_overlap=ga,
                         coarse_intermediate_bytes=write_bytes,output_allocation_bytes=alloc_bytes,epilogue_audit=audit,
                         tuning_config=json.dumps(cfg,sort_keys=True) if family!='humming-default' else 'default',**metrics)
                rows.append(row);csvwrite(root/'profile.csv',rows)
                print(f'M={m:4} {label:26} coarse={cu:9.1f} coarse+sel={cs:9.1f} head={head:9.1f} us x={native_us/head:.3f} top1={row["top1cov"]:.5f} recall20={row["recall20"]:.5f} overlap={row["global_overlap"]:.5f} audit={audit}',flush=True)
            if base is None:
                for sel in a.selector:
                    record('humming-default',f'default-{sel}',proj,lambda z:candidate_ids(proj(z),k,n,sel),m*n*2,m*n*2)
                    record('humming-matched',f'nostream-{sel}',matched_dense,lambda z:candidate_ids(matched_dense(z),k,n,sel),m*n*2,m*n*2)
            else:
                ww,ll=geom;cols=compact_columns(n,ww,ll);alloc_cols=n if a.dense_abi else cols*2
                def compact(z,*,poison=False):
                    q,s=proj.convert(z)[0]
                    out=torch.empty((len(z),alloc_cols),device=z.device,dtype=torch.float16)
                    if poison:out.view(torch.int32).fill_(0x12345678)
                    ret=layer(q,input_scale=s,tuning_config=cfg,outputs=out)
                    if ret.data_ptr()!=out.data_ptr():raise RuntimeError('Humming did not use supplied output buffer')
                    keys=out.view(torch.int32).reshape(-1)[:len(z)*cols].view(len(z),cols)
                    if poison and a.dense_abi and not bool((out.view(torch.int32).reshape(-1)[len(z)*cols:]==0x12345678).all()):
                        raise RuntimeError('dense ABI tail was written')
                    return keys
                expected=base['shapes'][str(m)]['local_hashes'][f'{ww}/{ll}']
                for j,z in enumerate((x,-x)):
                    keys=compact(z,poison=True)
                    actual=key_digest(keys)
                    if actual!=expected[j]:
                        dump(root/f'audit_failure_m{m}.json',dict(m=m,input_index=j,expected=expected[j],actual=actual,tuning_config=cfg))
                        raise RuntimeError(f'compact writer does not match dense FP16 local keys at M={m}, input={j}; not a quality threshold')
                    del keys
                record('humming-compact',f'epilogue-w{ww}-l{ll}',compact,lambda z:merge_keys(compact(z),n,ww,ll,k),m*cols*4,m*alloc_cols*2,audit=True)
        if base is None:
            torch.save(ref_ids,root/'ids.pt');dump(root/'reference.json',dict(meta=meta,shapes=refs))
        dump(root/'manifest.json',dict(complete=True,rows=len(rows)))


def _parent(a):
    from .common import dump,csvwrite
    import csv
    source=find_source();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    # Patch ALL sources before any benchmark, so an unsupported installed version
    # fails promptly rather than running a long dense control first.
    variants=[]
    for ww in dict.fromkeys(a.width):
        for ll in dict.fromkeys(a.local):
            root=a.out/f'w{ww}-l{ll}';root.mkdir()
            prepare_copy(source,root/'source',ww,ll,compact_abi=not a.dense_abi)
            variants.append((ww,ll,root))
    common=[sys.executable,'-m','swifthead.benchmarks.profile_humming_epilogue',
            '--model',a.model,'--out',str(a.out),'--m',*map(str,a.m),'--bits',str(a.bits),'--candidates',str(a.candidates),
            '--width',*map(str,a.width),'--local',*map(str,a.local),'--selector',*a.selector,'--refiner',a.refiner,
            '--mode',a.mode,'--seed',str(a.seed),'--fit-iters',str(a.fit_iters),'--repeats',str(a.repeats),'--trials',str(a.trials)]
    if a.hidden:common+=['--hidden',str(a.hidden.resolve())]
    if a.dense_abi:common+=['--dense-abi']
    env=os.environ.copy()
    subprocess.run(common+['--worker','dense'],env=env,check=True)
    results=[];errors=[]
    for ww,ll,root in variants:
        e=env.copy();e['PYTHONPATH']=str(root/'source')+os.pathsep+e.get('PYTHONPATH','')
        e['HUMMING_CACHE_DIR']=str(root/'jit-cache');e['HUMMING_DISABLE_PARALLEL_BUILD']='1'
        print(f'=== isolated Humming compact width={ww} local={ll} ===',flush=True)
        r=subprocess.run(common+['--worker','compact','--variant-width',str(ww),'--variant-local',str(ll)],env=e)
        if r.returncode:errors.append(dict(width=ww,local=ll,returncode=r.returncode))
        else:results.append(root)
    rows=[]
    for root in [a.out/'dense',*results]:
        with (root/'profile.csv').open() as f:rows.extend(csv.DictReader(f))
    csvwrite(a.out/'profile.csv',rows);dump(a.out/'manifest.json',dict(complete=not errors,rows=len(rows),failed=errors,source=str(source)))
    if errors:raise RuntimeError(f'one or more isolated variants failed: {errors}; completed rows are retained')


def main():
    a=parser().parse_args()
    if min(*a.m,a.candidates,a.fit_iters,a.repeats,a.trials)<1:raise ValueError('positive geometry required')
    if a.worker:_worker(a)
    else:_parent(a)

if __name__=='__main__':main()
