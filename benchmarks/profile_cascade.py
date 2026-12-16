"""One head load; compare direct K vs coarse C -> INT8 rerank -> FP16 K.
All timings include preparation and selection. Synthetic probes are not task
accuracy; --hidden accepts an actual hidden-state capture.
"""
import argparse
from pathlib import Path
import torch
from ..head import SwiftHead
from ..quantization import SUPPORTED_BITS
from ..selection import candidate_ids,compact_rescore,resolve_selector
from ..refinement import REFINERS
from ..cascade import quantize_rows,narrow
from .profile_large_m import load_weight,graph_us
from .live_runtime import timed,greedy_token
from .common import dump,csvwrite


def quality(ids,values,ref,initial,winner=None):
    # Fixed candidate IDs are unique per row; compare actual vocabulary IDs.
    def coverage(target):
        sorted_ids=ids.long().sort(1).values
        ix=torch.searchsorted(sorted_ids,target.contiguous())
        hit=(ix<ids.shape[1])&(sorted_ids.gather(1,ix.clamp(max=ids.shape[1]-1))==target)
        return float(hit.float().mean()),float(hit.all(1).float().mean())
    winner=ref[:,0] if winner is None else winner
    r1,_=coverage(winner[:,None]);r20,f20=coverage(ref[:,:min(20,ref.shape[1])]);r100,f100=coverage(ref)
    base=initial.long().sort(1).values;ii=torch.searchsorted(base,ids.long().contiguous())
    subset=bool(((ii<base.shape[1])&(base.gather(1,ii.clamp(max=base.shape[1]-1))==ids)).all())
    return dict(top1cov=r1,recall20=r20,full20=f20,recall100=r100,full100=f100,
                greedy_match=float((greedy_token(values,ids)==winner).float().mean()),subset_of_initial=subset)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--bits',type=float,choices=SUPPORTED_BITS,default=2)
    p.add_argument('--initial',type=int,default=512)
    p.add_argument('--k',type=int,nargs='+',default=[32,64,128,256,512])
    p.add_argument('--m',type=int,nargs='+',default=[1,16,32,64,128,256,512,1024])
    p.add_argument('--methods',nargs='+',choices=['direct','int8','int8-sorted'],default=['direct','int8','int8-sorted'])
    p.add_argument('--refiners',nargs='+',choices=REFINERS,default=['warp4','sorted4','sorted8'])
    p.add_argument('--coarse',choices=['packed','humming'],default='humming')
    p.add_argument('--selector',choices=['auto','individual','radix','flash'],default='individual')
    p.add_argument('--mode',choices=['graph','eager'],default='graph')
    p.add_argument('--hidden',type=Path);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--fit-iters',type=int,default=6);p.add_argument('--repeats',type=int,default=5);p.add_argument('--trials',type=int,default=3)
    return p

@torch.inference_mode()
def main():
    p=parser();a=p.parse_args()
    if min(*a.m,*a.k,a.initial,a.repeats,a.trials,a.fit_iters)<1 or max(a.k)>a.initial:p.error('invalid geometry')
    if not torch.cuda.is_available():p.error('CUDA required')
    if a.mode=='graph' and a.selector=='flash':p.error('use eager for explicit FlashInfer')
    dev=torch.device('cuda',torch.cuda.current_device());selector=resolve_selector(a.selector,dev,head_graph=a.mode=='graph')
    a.out.mkdir(parents=True,exist_ok=False)
    w,model,key=load_weight(a.model,dev);h=SwiftHead(w,bits=a.bits,iters=a.fit_iters)
    if a.initial>h.n:p.error('initial budget exceeds vocab')
    projection=None
    if a.coarse=='humming':
        from .profile_humming import Projection
        projection=Projection(h,'fp8','wide')
    q,s=(quantize_rows(w) if any(t!='direct' for t in a.methods) else (None,None))
    gen=torch.Generator(device=dev).manual_seed(a.seed)
    if a.hidden:
        xall=torch.load(a.hidden,map_location='cpu',weights_only=True)
        if isinstance(xall,dict):xall=xall['hidden']
        if xall.ndim!=2 or xall.shape[1]!=h.k or len(xall)<max(a.m) or not bool(torch.isfinite(xall).all()):raise ValueError('invalid hidden')
        xall=xall[:max(a.m)].to(dev,dtype=torch.float16).contiguous()
    else:xall=torch.randn((max(a.m),h.k),generator=gen,device=dev,dtype=torch.float16)
    if projection is not None:print('Humming preflight:',projection.verify(h,xall[:4]),flush=True)
    timer=lambda f:graph_us(f,dev,a.repeats,a.trials) if a.mode=='graph' else timed(f,dev,repeats=a.repeats,trials=a.trials)
    dump(a.out/'settings.json',dict(model=model,weight_key=key,bits=a.bits,initial=a.initial,coarse=a.coarse,selector=selector,mode=a.mode,synthetic=a.hidden is None,seed=a.seed,extra_int8_bytes=0 if q is None else q.numel()+4*s.numel()))
    rows=[]
    for m in sorted(set(a.m)):
        x=xall[:m].contiguous()
        def coarse(z):return projection(z) if projection is not None else h.coarse(z)
        def native():return torch.nn.functional.linear(x,w)
        native_values=native();ref=native_values.topk(min(100,h.n),dim=1).indices
        winner=native_values.argmax(dim=1);del native_values
        scores=coarse(x);initial=candidate_ids(scores,a.initial,h.n,selector)
        nu=timer(native);cu=timer(lambda:coarse(x))
        for k in sorted(set(a.k+[a.initial])):
            for method in dict.fromkeys(a.methods+['direct']):
                if k==a.initial and method!='direct':continue
                def pick(z,logits):
                    ids=candidate_ids(logits,k if method=='direct' else a.initial,h.n,selector)
                    return ids if method=='direct' else narrow(z,q,s,ids,k,sorted_jobs=method=='int8-sorted')
                ids=pick(x,scores);select_us=timer(lambda:pick(x,scores))
                mid_us=None if method=='direct' else timer(lambda:narrow(x,q,s,initial,k,sorted_jobs=method=='int8-sorted'))
                for r in a.refiners:
                    def full(z):
                        j=pick(z,coarse(z));return compact_rescore(z,w,j,r),j
                    values=compact_rescore(x,w,ids,r);qual=quality(ids,values,ref,initial,winner)
                    if not bool(torch.isfinite(values).all()):raise RuntimeError('nonfinite logits')
                    ru=timer(lambda:compact_rescore(x,w,ids,r));hu=timer(lambda:full(x))
                    row=dict(m=m,k=k,initial=a.initial,method=method,refiner=r,coarse_us=cu,select_and_mid_us=select_us,mid_us=mid_us,refine_us=ru,head_us=hu,native_us=nu,head_speedup=nu/hu,unique_ids=int(ids.unique().numel()),**qual)
                    rows.append(row);csvwrite(a.out/'profile.csv',rows)
                    print(f'M={m:4} K={k:3} {method:11} {r:8} head={hu:8.1f} us ({nu/hu:.3f}x) mid={mid_us or 0:7.1f} refine={ru:7.1f} top1={qual["top1cov"]:.4f} full20={qual["full20"]:.4f} recall100={qual["recall100"]:.4f}',flush=True)
        del scores,initial,ref,winner
        torch.cuda.synchronize(dev);torch.cuda.empty_cache()
    dump(a.out/'manifest.json',dict(complete=True,rows=len(rows),note='INT8 intermediate approximate; original FP16 final. No task quality guarantee.'))

if __name__=='__main__':main()
