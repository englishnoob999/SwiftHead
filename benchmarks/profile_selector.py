"""Benchmark global/local selectors and coarse-selection fusion on the actual head.
Graph timings include GPU work of all stages in each measured route, not Python
allocation/capture overhead. Hidden
states default to synthetic normal; quality is candidate containment, not task accuracy.
"""
import argparse
from pathlib import Path
import torch
from ..head import SwiftHead
from ..quantization import SUPPORTED_BITS
from ..selection import candidate_ids,compact_rescore
from ..tile_selection import LOCAL_METHODS,local_geometry,valid_slots
from ..coarse_local import packed_mma_local,HummingTiles
from ..refinement import REFINERS
from .profile_large_m import load_weight,graph_us
from .live_runtime import timed,greedy_token
from .profile_humming import Projection
from .profile_cascade import quality
from .common import dump,csvwrite


def load_selector_weight(model,device):
    """Load the reduced vocabulary EAGLE3 head, without executing remote code."""
    import json
    from ..assets import resolve_model
    from safetensors import safe_open
    path=resolve_model(model);cfg=json.loads((path/'config.json').read_text())
    if 'draft_vocab_size' not in cfg:return load_weight(model,device)
    n=int(cfg['draft_vocab_size']);k=int(cfg.get('transformer_layer_config',cfg)['hidden_size'])
    key='lm_head.weight';index=path/'model.safetensors.index.json'
    shard=json.loads(index.read_text())['weight_map'][key] if index.is_file() else 'model.safetensors'
    with safe_open(str(path/shard),framework='pt',device='cpu') as f:
        v=f.get_slice(key)
        if list(v.get_shape())!=[n,k]:raise ValueError('EAGLE3 draft head shape mismatch')
        w=torch.empty((n,k),device=device,dtype=torch.float16)
        for lo in range(0,n,4096):w[lo:lo+4096].copy_(v[lo:lo+4096].half())
    return w,str(path),key


def checked(ids,n,k):
    if ids.ndim!=2 or ids.shape[1]!=k or not bool(((ids>=0)&(ids<n)).all()):
        raise RuntimeError('invalid candidate IDs')
    s=ids.sort(dim=1).values
    if bool((s[:,1:]==s[:,:-1]).any()):raise RuntimeError('duplicate candidate IDs')
    return ids


def overlap(a,b):
    s=b.long().sort(dim=1).values
    a=a.long().contiguous();j=torch.searchsorted(s,a)
    return float(((j<s.shape[1])&(s.gather(1,j.clamp(max=s.shape[1]-1))==a)).float().mean())


def graph_audit(fn,x,n,k):
    """Changed input replay: check actual IDs, not just a successful capture."""
    xx=x.clone();dev=x.device;side=torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):fn(xx);fn(xx)
    torch.cuda.current_stream(dev).wait_stream(side);torch.cuda.synchronize(dev)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=side):out=fn(xx)
    scores=[]
    for z in (x,(-x).contiguous()):
        expected=checked(fn(z),n,k);xx.copy_(z);g.replay()
        scores.append(overlap(expected,checked(out,n,k)))
    torch.cuda.synchronize(dev);del out,g
    return min(scores)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bits',type=float,choices=SUPPORTED_BITS,default=2.)
    p.add_argument('--candidates',type=int,default=128)
    p.add_argument('--m',type=int,nargs='+',default=[1,16,32,64,128,256,512,1024])
    p.add_argument('--coarse',choices=['packed','humming'],default='humming')
    p.add_argument('--selectors',nargs='+',choices=['individual','radix','flash','flashgraph','flashgraph8192','flashgraph4096',*LOCAL_METHODS],default=['individual','radix',*LOCAL_METHODS])
    p.add_argument('--families',nargs='+',choices=['dense','mma-fused','humming-shard'],default=['dense'])
    p.add_argument('--mma-rp',type=int,nargs='+',choices=[1,2,4,8],default=[1,2,4])
    p.add_argument('--mma-nw',type=int,nargs='+',choices=[1,2,4],default=[2,4])
    p.add_argument('--mma-local',type=int,nargs='+',default=[1,2,4])
    p.add_argument('--shard-width',type=int,nargs='+',default=[8192,16384,32768])
    p.add_argument('--shard-local',type=int,nargs='+',default=[32,64,128])
    p.add_argument('--refiner',choices=REFINERS,default='warp4')
    p.add_argument('--mode',choices=['graph','eager'],default='graph')
    p.add_argument('--hidden',type=Path);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--fit-iters',type=int,default=6);p.add_argument('--repeats',type=int,default=5);p.add_argument('--trials',type=int,default=3)
    p.add_argument('--skip-graph-audit',action='store_true')
    return p


@torch.inference_mode()
def main():
    p=parser();a=p.parse_args()
    if not torch.cuda.is_available():p.error('CUDA required')
    if min(*a.m,a.candidates,a.fit_iters,a.repeats,a.trials,*a.mma_local,*a.shard_width,*a.shard_local)<1:p.error('positive geometry required')
    if a.mode=='graph' and 'dense' in a.families and 'flash' in a.selectors:p.error('use explicit flashgraph for graph or flash for eager')
    dev=torch.device('cuda',torch.cuda.current_device());a.out.mkdir(parents=True,exist_ok=False)
    w,model,key=load_selector_weight(a.model,dev);h=SwiftHead(w,bits=a.bits,iters=a.fit_iters);n=h.n;k=a.candidates
    if k>n:p.error('K exceeds vocabulary')
    if a.hidden:
        xall=torch.load(a.hidden,map_location='cpu',weights_only=True)
        if isinstance(xall,dict):xall=xall['hidden']
        if xall.ndim!=2 or xall.shape[1]!=h.k or len(xall)<max(a.m):raise ValueError('invalid hidden shape')
        xall=xall[:max(a.m)].to(dev,dtype=torch.float16).contiguous()
    else:xall=torch.randn((max(a.m),h.k),device=dev,dtype=torch.float16,generator=torch.Generator(device=dev).manual_seed(a.seed))
    if not bool(torch.isfinite(xall).all()):raise ValueError('nonfinite hidden')
    cfg={key:str(v) if isinstance(v,Path) else v for key,v in vars(a).items()}
    cfg.update(model_snapshot=model,weight_key=key,vocab=n,hidden_size=h.k,device=torch.cuda.get_device_name(dev),sm=list(torch.cuda.get_device_capability(dev)),synthetic=a.hidden is None,torch_version=str(torch.__version__))
    dump(a.out/'settings.json',cfg)
    timer=lambda f:graph_us(f,dev,a.repeats,a.trials) if a.mode=='graph' else timed(f,dev,repeats=a.repeats,trials=a.trials)
    ms=sorted(set(a.m));native={};rows=[]
    for m in ms:
        x=xall[:m];f=lambda:torch.nn.functional.linear(x,w)
        y=f();native[m]=(timer(f),y.topk(min(100,n),dim=-1).indices,y.argmax(-1));del y
    def run(m,family,label,select,initial,bytes_out,*,selector_us=None,coarse_us=None,storage=None):
        x=xall[:m];nu,ref,win=native[m];ids=checked(select(x),n,k);values=compact_rescore(x,w,ids,a.refiner)
        if not bool(torch.isfinite(values).all()):raise RuntimeError('nonfinite refinement')
        metrics=quality(ids,values,ref,initial,win)
        graph_match=graph_audit(select,x,n,k) if a.mode=='graph' and not a.skip_graph_audit else None
        if graph_match is not None and graph_match<1:print(f'WARNING: {label} changed-data graph set overlap={graph_match:.6f} (ties may differ)',flush=True)
        def full():
            i=select(x);return compact_rescore(x,w,i,a.refiner),i
        cs=timer(lambda:select(x));head=timer(full)
        row=dict(m=m,k=k,family=family,method=label,mode=a.mode,refiner=a.refiner,
                 coarse_us=coarse_us,selector_us=selector_us,coarse_select_us=cs,
                 refine_us=timer(lambda:compact_rescore(x,w,ids,a.refiner)),head_us=head,
                 native_us=nu,head_x=nu/head,greedy_us=timer(lambda:greedy_token(*full())),
                 global_overlap=overlap(initial,ids),graph_set_overlap=graph_match,
                 coarse_intermediate_bytes=bytes_out,coarse_weight_bytes=storage,**metrics)
        rows.append(row);csvwrite(a.out/'profile.csv',rows)
        print(f'M={m:4} {label:30} select+coarse={cs:9.1f} head={head:9.1f} us x={nu/head:.3f} recall20={row["recall20"]:.5f} top1={row["top1cov"]:.5f} global={row["global_overlap"]:.5f}',flush=True)
    if 'dense' in a.families:
        proj=Projection(h,'fp8','wide') if a.coarse=='humming' else None
        if proj is not None:print('Humming preflight:',proj.verify(h,xall[:4]),flush=True)
        coarse=(lambda z:proj(z)) if proj is not None else (lambda z:h.coarse(z))
        for m in ms:
            x=xall[:m];q=coarse(x);init=checked(candidate_ids(q,k,n,'individual'),n,k);cu=timer(lambda:coarse(x))
            for method in a.selectors:
                if method.startswith('local') and valid_slots(n,*local_geometry(method))<k:continue
                f=lambda z: candidate_ids(coarse(z),k,n,method)
                su=timer(lambda:candidate_ids(q,k,n,method))
                run(m,'dense',a.coarse+'-'+method,f,init,m*n*2,selector_us=su,coarse_us=cu,storage=proj.bytes if proj is not None else None)
            del q,init
        del proj
    if 'mma-fused' in a.families:
        for m in ms:
            x=xall[:m]
            for nw in a.mma_nw:
                for rp in a.mma_rp:
                    if nw*rp>16:continue
                    coarse=lambda z:h.coarse(z,route='mma_fp16',warps=4,rp=rp,tile=32*nw)
                    q=coarse(x);init=checked(candidate_ids(q,k,n,'individual'),n,k)
                    run(m,'mma-dense',f'mma-nw{nw}-rp{rp}-dense',lambda z:candidate_ids(coarse(z),k,n,'individual'),init,m*n*2)
                    del q
                    for cap in a.mma_local:
                        if cap>nw*8 or valid_slots(n,nw*8,cap)<k:continue
                        f=lambda z:packed_mma_local(h,z,k,nw=nw,rp=rp,local=cap)
                        run(m,'mma-fused',f'mma-nw{nw}-rp{rp}-local{cap}',f,init,m*((h.np+nw*8-1)//(nw*8))*cap*6)
    if 'humming-shard' in a.families:
        # Only one extra transformed set at once; never store a dense full-vocab output.
        proj=Projection(h,'fp8','wide');initial={}
        for m in ms:
            x=xall[:m];q=proj(x);initial[m]=checked(candidate_ids(q,k,n,'individual'),n,k)
            run(m,'humming-dense','humming-global',lambda z:candidate_ids(proj(z),k,n,'individual'),initial[m],m*n*2,storage=proj.bytes);del q
        del proj;torch.cuda.empty_cache()
        for width in a.shard_width:
            if width>=n:continue
            if not any(cap<=width and valid_slots(n,width,cap)>=k for cap in a.shard_local):continue
            tiles=HummingTiles(h,width)
            for m in ms:
                for cap in a.shard_local:
                    if cap>width or valid_slots(n,width,cap)<k:continue
                    # Logical live dense shard + compact candidate buffers; not measured peak memory.
                    intermediate=m*(min(n,width)*2+valid_slots(n,width,cap)*6)
                    run(m,'humming-shard',f'humming-shard{width}-local{cap}',lambda z:tiles.select(z,k,cap),initial[m],intermediate,storage=tiles.bytes)
            del tiles;torch.cuda.empty_cache()
    dump(a.out/'manifest.json',dict(complete=True,rows=len(rows)))

if __name__=='__main__':main()
