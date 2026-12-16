"""Fast, head-only crossover diagnosis; load actual weights once, no vLLM or dataset.
Synthetic activations by default. Optional real hidden tensor. CUDA timings are
standalone stream spans, not additive E2E timings or an accuracy evaluation.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from ..assets import resolve_model, load_model
from ..head import SwiftHead
from ..selection import candidate_ids, compact_rescore, resolve_selector
from ..quantization import SUPPORTED_BITS
from .common import dump, csvwrite
from .live_runtime import timed, greedy_token, same_candidates


def load_weight(model, device):
    """Use explicit FP16 lm_head, or the actual tied embedding for a tied model."""
    from safetensors import safe_open
    path = resolve_model(model)
    cfg = json.loads((path/'config.json').read_text())
    if not cfg.get('tie_word_embeddings', False):
        w, meta = load_model(path, device)
        return w[:meta['vocab']], str(path), 'lm_head.weight'
    key = 'model.embed_tokens.weight'
    idx = path/'model.safetensors.index.json'
    shard = json.loads(idx.read_text())['weight_map'][key] if idx.is_file() else 'model.safetensors'
    n, k = int(cfg['vocab_size']), int(cfg['hidden_size'])
    w = torch.empty((n,k),dtype=torch.float16,device=device)
    with safe_open(str(path/shard),framework='pt',device='cpu') as f:
        view=f.get_slice(key); shape=view.get_shape()
        if len(shape)!=2 or shape[0]<n or shape[1]!=k:
            raise ValueError('tied embedding geometry mismatch')
        for lo in range(0,n,4096):
            hi=min(n,lo+4096); w[lo:hi].copy_(view[lo:hi].half())
    return w, str(path), key


def logical_bytes(m, n, k, c, bits, rp):
    """Logical weight reads, NOT measured DRAM traffic or a lower bound on native GEMM."""
    return dict(native_weight_bytes=n*k*2,
                coarse_one_pass_bytes=n*k*bits/8,
                coarse_mma_tile_weight_bytes=n*k*bits/8*math.ceil(m/(16*rp)) if m>2 else None,
                refine_weight_bytes=m*c*k*2,
                coarse_logits_bytes=m*n*2)


def configs(m, sweep):
    # Explicitly record the effective auto route's MMA tile rather than the
    # ignored tile=32 argument on large shapes.
    base=dict(route='auto' if m<=2 else 'mma_fp16',warps=4,rp=1,
              tile=32 if m<=2 else (64 if m<16 else 128),refiner='warp4')
    yield base
    if sweep and m>2:
        # Same arithmetic family. Existing MMA register-reuse options only.
        for rp,tile in ((2,128),(4,128),(8,64)):
            yield dict(route='mma_fp16',warps=4,rp=rp,tile=tile,refiner='warp4')
        yield dict(base,refiner='warp8')  # isolate refinement change
        yield dict(route='mma_fp16',warps=8,rp=2,tile=128,refiner='warp4')


def graph_us(fn, device, repeats, trials):
    # One isolated graph at a time: don't retain every stage/shape's private pool.
    side=torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        fn(); fn()
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize(device)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=side):
        result=fn()  # hold output alive through replay
    us=timed(graph.replay,device,repeats=repeats,trials=trials)
    del result, graph
    return us


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--bits',type=float,choices=SUPPORTED_BITS,default=2.)
    p.add_argument('--candidates',type=int,default=512)
    p.add_argument('--m',nargs='+',type=int,default=[1,8,16,32,64,128,256,512,1024])
    p.add_argument('--selector',choices=['auto','individual','radix','flash'],default='individual')
    p.add_argument('--mode',choices=['graph','eager','both'],default='graph')
    p.add_argument('--sweep',action='store_true',help='Try existing rp=2/4/8 and warp8 configurations; never change live routing')
    p.add_argument('--hidden',type=Path,help='Optional FP16 [rows,K] tensor, or dict with hidden key')
    p.add_argument('--fit-iters',type=int,default=6);p.add_argument('--repeats',type=int,default=8)
    p.add_argument('--trials',type=int,default=3);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if min(*a.m,a.candidates,a.fit_iters,a.repeats,a.trials)<1 or max(a.m)>65535:p.error('invalid geometry')
    if a.out.exists():p.error('choose a new --out')
    if not torch.cuda.is_available():p.error('CUDA required')
    dev=torch.device('cuda',torch.cuda.current_device())
    if a.mode!='eager' and a.selector=='flash':p.error('FlashInfer graph path is not qualified; use individual or --mode eager')
    selector=resolve_selector(a.selector,dev,head_graph=a.mode!='eager')
    a.out.mkdir(parents=True)
    settings={key:str(value) if isinstance(value,Path) else value for key,value in vars(a).items()}
    settings.update(device=torch.cuda.get_device_name(dev),sm=list(torch.cuda.get_device_capability(dev)),resolved_selector=selector,
                    torch_version=str(torch.__version__),hidden_kind='provided' if a.hidden else 'synthetic_normal')
    dump(a.out/'settings.json',settings)
    with torch.inference_mode():
        w,model,key=load_weight(a.model,dev); n,k=w.shape
        if a.candidates>n:p.error('candidate count exceeds vocabulary')
        h=SwiftHead(w,bits=a.bits,iters=a.fit_iters)
        settings.update(model_snapshot=model,weight_key=key,vocab=n,hidden_size=k)
        dump(a.out/'settings.json',settings)
        if a.hidden:
            xall=torch.load(a.hidden,map_location='cpu',weights_only=True)
            if isinstance(xall,dict):xall=xall['hidden']
            if xall.ndim!=2 or xall.shape[1]!=k or len(xall)<max(a.m) or not torch.isfinite(xall).all():
                raise ValueError('hidden tensor geometry/finite check failed')
            xall=xall[:max(a.m)].to(dev,dtype=torch.float16).contiguous()
        else:
            g=torch.Generator(device=dev).manual_seed(a.seed)
            xall=torch.randn((max(a.m),k),generator=g,device=dev,dtype=torch.float16)
        modes=['eager','graph'] if a.mode=='both' else [a.mode]
        rows=[]
        for m in sorted(set(a.m)):
            x=xall[:m].contiguous()
            native=lambda: torch.nn.functional.linear(x,w)
            native_top1=lambda: native().argmax(dim=-1)
            native_times={}
            def measure(fn,mode):
                return (graph_us(fn,dev,a.repeats,a.trials) if mode=='graph' else
                        timed(fn,dev,repeats=a.repeats,trials=a.trials))
            for mode in modes:
                native_times[mode]=(measure(native,mode),measure(native_top1,mode))
            ref=None
            for config in configs(m,a.sweep):
                kw={key:val for key,val in config.items() if key!='refiner'}
                coarse=lambda: h.coarse(x,**kw)
                q=coarse(); ids=candidate_ids(q,a.candidates,n,selector)
                values=compact_rescore(x,w,ids,config['refiner'])
                if not bool(torch.isfinite(q).all()) or not bool(torch.isfinite(values).all()):
                    raise RuntimeError('nonfinite projection; profile aborted')
                if ref is None: ref=(values,ids)
                same=same_candidates(ref,(values,ids))
                unique=int(ids.unique().numel())
                select=lambda: candidate_ids(q,a.candidates,n,selector)
                refine=lambda: compact_rescore(x,w,ids,config['refiner'])
                full=lambda: h.candidates(x,a.candidates,selector=selector,**config)
                full_top1=lambda: greedy_token(*full())
                for mode in modes:
                    dense_us,dense_top1_us=native_times[mode]
                    row=dict(m=m,mode=mode,bits=a.bits,candidates=a.candidates,selector=selector,**config,
                             same_candidates_as_default=same,unique_ids=unique,
                             candidate_reuse=m*a.candidates/unique,
                             native_us=dense_us,native_top1_us=dense_top1_us,
                             coarse_us=measure(coarse,mode),select_us=measure(select,mode),
                             refine_us=measure(refine,mode),swift_us=measure(full,mode),
                             swift_top1_us=measure(full_top1,mode),
                             **logical_bytes(m,n,k,a.candidates,a.bits,config['rp']))
                    row['head_speedup']=dense_us/row['swift_us'];row['top1_speedup']=dense_top1_us/row['swift_top1_us']
                    rows.append(row);csvwrite(a.out/'profile.csv',rows)
                    print(f"M={m:4} {mode:5} rp={config['rp']} tile={config['tile']:3} {config['refiner']} "
                          f"native={dense_us:8.1f} coarse={row['coarse_us']:8.1f} select={row['select_us']:7.1f} "
                          f"refine={row['refine_us']:8.1f} swift={row['swift_us']:8.1f} us "
                          f"head={row['head_speedup']:.3f}x top1={row['top1_speedup']:.3f}x "
                          f"reuse={row['candidate_reuse']:.2f}x same={same}",flush=True)
                del q,ids,values
            del ref
        dump(a.out/'manifest.json',dict(complete=True,rows=len(rows),note='Synthetic or supplied hidden states; no vLLM sampler/Verifier/staging; fixed-input graph replay. Stage times not additive.'))

if __name__=='__main__':main()
