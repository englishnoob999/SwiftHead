"""Fast, fixed-candidate refinement ablation: compare actual FP16 dot products.

One model head, no vLLM. All methods see identical candidate IDs and hidden
states. Sorting is charged in full. Prepared-kernel timings are diagnostic only.
Synthetic normal hidden states unless --hidden points to a real capture.
"""
import argparse
from pathlib import Path
import torch
from ..head import SwiftHead
from ..quantization import SUPPORTED_BITS
from ..selection import candidate_ids, compact_rescore, resolve_selector
from ..refinement import REFINERS, EXPERIMENTAL_REFINERS, SORTED_WARP, UNION, VECTOR, prepare_jobs, run_prepared, uses_sort
from .profile_large_m import graph_us
from .profile_selector import load_selector_weight
from .live_runtime import timed, greedy_token
from .common import csvwrite, dump

DEFAULT_METHODS=('warp4','warp8','tiled','sorted4','sorted8','reuse4','reuse8','reuse16','tc16raw','tc16','tc16k128','tc32','union16','union32')


def run_stats(ids, chunks=(2,4,8,16)):
    """Logical weight reuse, not actual cache hits or DRAM traffic."""
    z=ids.flatten().sort().values
    jobs=z.numel()
    starts=torch.ones_like(z,dtype=torch.bool)
    starts[1:]=z[1:]!=z[:-1]
    unique=int(starts.sum())
    out=dict(jobs=jobs,unique_ids=unique,candidate_reuse=jobs/unique)
    for p in chunks:
        # Every chunk boundary starts a fresh run even when token ID matches.
        split=starts.clone();split[::p]=True
        runs=int(split.sum());out[f'logical_loads_p{p}']=runs;out[f'logical_reuse_p{p}']=jobs/runs
    m,c=ids.shape
    for r in (16,32):
        g=(m+r-1)//r
        padded=torch.nn.functional.pad(ids,(0,0,0,g*r-m),value=-1).reshape(g,r*c)
        v=padded.sort(dim=1).values
        first=torch.ones_like(v,dtype=torch.bool);first[:,1:]=v[:,1:]!=v[:,:-1]
        loads=int((first&(v>=0)).sum())
        out[f'union_loads_r{r}']=loads;out[f'union_reuse_r{r}']=jobs/loads
    return out


def value_metrics(values, ref, dense, ids):
    if not bool(torch.isfinite(values).all()):raise RuntimeError('nonfinite refinement')
    d=(values.float()-ref.float()).abs();e=(values.float()-dense.float()).abs()
    # Candidate ordering is identical; compare actual token IDs under same tie rule.
    # Top-k uses PyTorch tie ordering, not a strict sampler support guarantee.
    k=min(20,ids.shape[1]);a=values.topk(k,dim=1).indices;b=ref.topk(k,dim=1).indices
    return dict(bit_exact=bool(torch.equal(values.view(torch.int16),ref.view(torch.int16))),
        bit_match_fraction=float((values.view(torch.int16)==ref.view(torch.int16)).float().mean()),
        max_abs_vs_warp=float(d.max()),mean_abs_vs_warp=float(d.mean()),max_abs_vs_dense=float(e.max()),
        greedy_match_vs_warp=float((greedy_token(values,ids)==greedy_token(ref,ids)).float().mean()),
        greedy_match_vs_dense_candidates=float((greedy_token(values,ids)==greedy_token(dense,ids)).float().mean()),
        top20_recall_vs_warp=float((a[:,:,None]==b[:,None,:]).any(dim=2).float().mean()))


def graph_check(fn,x,ids,device):
    """Replay with changed hidden states AND candidate IDs. No stale sort plans."""
    xx=x.clone();ii=ids.clone()
    side=torch.cuda.Stream(device=device);side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):fn(xx,ii);fn(xx,ii)
    torch.cuda.current_stream(device).wait_stream(side);torch.cuda.synchronize(device)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=side):out=fn(xx,ii)
    x2=(-x).contiguous();i2=ids.roll(1,dims=1).roll(1,dims=0).contiguous()
    for z,j in ((x,ids),(x2,i2)):
        expected=fn(z,j);xx.copy_(z);ii.copy_(j);g.replay()
        if not torch.equal(expected.view(torch.int16),out.view(torch.int16)):
            raise RuntimeError('graph replay differs from eager with changed input/IDs')
    torch.cuda.synchronize(device);del g,out
    return True


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bits',type=float,choices=SUPPORTED_BITS,default=2.)
    p.add_argument('--candidates',type=int,default=512)
    p.add_argument('--m',nargs='+',type=int,default=[1,8,16,32,64,128,256,512,1024])
    p.add_argument('--methods',nargs='+',choices=REFINERS,default=DEFAULT_METHODS)
    p.add_argument('--coarse',choices=['packed','humming'],default='humming',help='Generate fixed candidate IDs using actual coarse path')
    p.add_argument('--ids-mode',choices=['coarse','shared','compact'],default='coarse',help='compact uses dense FP16 local-key reference to reproduce compact IDs; shared is artificial')
    p.add_argument('--width',type=int,choices=[32,64],default=64)
    p.add_argument('--local',type=int,choices=[1,2,4],default=1)
    p.add_argument('--selector',choices=['auto','individual','radix','flash'],default='individual')
    p.add_argument('--mode',choices=['graph','eager','both'],default='graph')
    p.add_argument('--hidden',type=Path);p.add_argument('--fit-iters',type=int,default=6)
    p.add_argument('--repeats',type=int,default=8);p.add_argument('--trials',type=int,default=3);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--full',action='store_true',help='Also measure actual coarse+selector+refinement path (only coarse ID mode)')
    p.add_argument('--skip-graph-check',action='store_true',help='Skip changed-data replay audit, timing only')
    return p


@torch.inference_mode()
def main():
    p=parser();a=p.parse_args()
    if min(*a.m,a.candidates,a.fit_iters,a.repeats,a.trials)<1:p.error('positive geometry required')
    if a.full and a.ids_mode!='coarse':p.error('--full requires coarse IDs (compact is simulated only for ID generation)')
    if a.ids_mode=='compact' and a.coarse!='humming':p.error('--ids-mode compact requires Humming')
    if not torch.cuda.is_available():p.error('CUDA required')
    if a.mode!='eager' and a.selector=='flash':p.error('use individual/radix/auto for graph')
    dev=torch.device('cuda',torch.cuda.current_device());selector=resolve_selector(a.selector,dev,head_graph=a.mode!='eager')
    a.out.mkdir(parents=True,exist_ok=False)
    w,model,key=load_selector_weight(a.model,dev);h=SwiftHead(w,bits=a.bits,iters=a.fit_iters)
    if a.candidates>h.n:p.error('candidate budget exceeds vocabulary')
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    settings.update(model_snapshot=model,weight_key=key,hidden_kind='real_or_provided' if a.hidden else 'synthetic_normal',vocab=h.n,hidden_size=h.k,
                    resolved_selector=selector,device=torch.cuda.get_device_name(dev),sm=list(torch.cuda.get_device_capability(dev)),torch_version=str(torch.__version__))
    dump(a.out/'settings.json',settings)
    projection=None
    if a.coarse=='humming':
        from .profile_humming import Projection
        projection=Projection(h,'fp8','wide')
    if a.hidden:
        xall=torch.load(a.hidden,map_location='cpu',weights_only=True)
        if isinstance(xall,dict):xall=xall['hidden']
        if xall.ndim!=2 or xall.shape[1]!=h.k or len(xall)<max(a.m) or not bool(torch.isfinite(xall).all()):raise ValueError('invalid hidden tensor')
        xall=xall[:max(a.m)].to(dev,dtype=torch.float16).contiguous()
    else:
        gen=torch.Generator(device=dev).manual_seed(a.seed)
        xall=torch.randn((max(a.m),h.k),device=dev,dtype=torch.float16,generator=gen)
    if projection is not None:
        # Same official Humming repack preflight as previous profiles.
        print('Humming preflight:',projection.verify(h,xall[:min(4,len(xall))]),flush=True)
    rows=[];modes=['eager','graph'] if a.mode=='both' else [a.mode]
    for m in sorted(set(a.m)):
        x=xall[:m].contiguous()
        def coarse():return projection(x) if projection is not None else h.coarse(x)
        def select():return candidate_ids(coarse(),a.candidates,h.n,selector)
        if a.ids_mode=='compact':
            from ..humming_epilogue import pack_dense_keys,merge_keys
            from .profile_humming_epilogue import _config
            if len(projection.parts)!=1:raise ValueError('compact requires one projection')
            layer=projection.parts[0][0];cfg=_config(layer,m,dev)
            q,s=projection.convert(x)[0]
            logits=layer(q,input_scale=s,tuning_config=cfg)
            # Bound temporary int32 key generation to 16 rows; this is
            # diagnostic only, outside measured refinement latency.
            ids=torch.cat([merge_keys(pack_dense_keys(logits[i:i+16],a.width,a.local),h.n,a.width,a.local,a.candidates)
                           for i in range(0,m,16)],dim=0).contiguous()
            del q,s,logits
        else:ids=select().contiguous()
        if a.ids_mode=='shared':ids=ids[:1].expand_as(ids).contiguous()
        if not bool(((ids>=0)&(ids<h.n)).all()):raise RuntimeError('candidate ID out of range')
        stats=run_stats(ids)
        if a.ids_mode=='compact':stats.update(compact_width=a.width,compact_local=a.local)
        native=lambda:torch.nn.functional.linear(x,w)
        dense=native().gather(1,ids.long());ref=compact_rescore(x,w,ids,'warp4')
        def measure(fn,mode):
            return graph_us(fn,dev,a.repeats,a.trials) if mode=='graph' else timed(fn,dev,repeats=a.repeats,trials=a.trials)
        base_times={mode:measure(lambda:compact_rescore(x,w,ids,'warp4'),mode) for mode in modes}
        native_times={mode:measure(native,mode) for mode in modes} if a.full else {}
        for method in dict.fromkeys(a.methods):
            fn=lambda z,j:compact_rescore(z,w,j,method)
            values=fn(x,ids);metrics=value_metrics(values,ref,dense,ids)
            # Run-sharing paths intentionally preserve warp4's exact FMA sequence.
            if method in SORTED_WARP and not metrics['bit_exact']:
                raise RuntimeError(f'{method} changed FP16 result vs warp4')
            checked=None
            if 'graph' in modes and not a.skip_graph_check:
                checked=graph_check(fn,x,ids,dev)
            prepared=prepare_jobs(ids,method) if method in EXPERIMENTAL_REFINERS else None
            for mode in modes:
                full=lambda:compact_rescore(x,w,select(),method)
                t=measure(lambda:fn(x,ids),mode)
                prep=measure(lambda:prepare_jobs(ids,method),mode) if method in UNION or uses_sort(method) else None
                kernel=measure(lambda:run_prepared(x,w,ids,method,prepared),mode) if prepared is not None else t
                e2e=measure(full,mode) if a.full else None
                row=dict(m=m,mode=mode,method=method,bits=a.bits,candidates=a.candidates,coarse=a.coarse,ids_mode=a.ids_mode,
                         **stats,warp4_us=base_times[mode],prepare_us=prep,kernel_us=kernel,refine_us=t,
                         speedup=base_times[mode]/t,head_us=e2e,native_us=native_times.get(mode),
                         head_speedup=native_times[mode]/e2e if e2e is not None else None,graph_changed_data_ok=checked,**metrics)
                rows.append(row);csvwrite(a.out/'profile.csv',rows)
                print(f'M={m:4} {mode} {method:10} sort={prep or 0:7.1f} kernel={kernel:8.1f} refine={t:8.1f} us '
                      f'speedup={row["speedup"]:.3f}x reuse={stats["candidate_reuse"]:.2f}x '
                      f'exact={metrics["bit_exact"]} top1={metrics["greedy_match_vs_warp"]:.4f} maxdiff={metrics["max_abs_vs_warp"]:.5g}' +
                      (f' head={e2e:.1f}us ({row["head_speedup"]:.3f}x)' if e2e is not None else ''),flush=True)
            del values,prepared
        del ids,ref,dense
        torch.cuda.synchronize(dev);torch.cuda.empty_cache()
    dump(a.out/'manifest.json',dict(complete=True,rows=len(rows),note='Fixed candidate IDs, synthetic unless hidden provided. Independent timings; no task accuracy claim.'))

if __name__=='__main__':main()
