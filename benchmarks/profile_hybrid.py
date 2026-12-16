"""Measure the actual hybrid dispatcher without loading vLLM or a dataset."""
from ..tile_selection import SELECTORS
import argparse
from pathlib import Path
import torch
from ..head import SwiftHead
from ..quantization import SUPPORTED_BITS
from ..selection import resolve_selector
from ..refinement import REFINERS
from .profile_large_m import load_weight, graph_us
from .live_runtime import timed
from .hybrid_backend import HybridBackend, BACKENDS
from .common import dump,csvwrite

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--bits',type=float,choices=SUPPORTED_BITS,default=2)
    p.add_argument('--candidates',type=int,default=512)
    p.add_argument('--m',type=int,nargs='+',default=[1,8,16,32,64,128,256,512,1024])
    p.add_argument('--backend',choices=BACKENDS,default='auto')
    p.add_argument('--selector',choices=SELECTORS,default='auto')
    p.add_argument('--mode',choices=['graph','eager'],default='graph')
    p.add_argument('--refiner',choices=REFINERS+('auto',),default='warp4')
    p.add_argument('--fit-iters',type=int,default=6);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--greedy',action='store_true',help='Include greedy argmax, as in draft execution')
    p.add_argument('--hidden',type=Path,help='Optional torch-saved [M,H] hidden tensor, enough rows for max M')
    a=p.parse_args()
    if min(*a.m,a.candidates,a.fit_iters)<1 or max(a.m)>65535:p.error('invalid geometry')
    if not torch.cuda.is_available():p.error('CUDA required')
    if a.mode=='graph' and a.selector=='flash':p.error('graph requires individual, radix or auto')
    dev=torch.device('cuda',torch.cuda.current_device()); selector=resolve_selector(a.selector,dev,head_graph=a.mode=='graph')
    a.out.mkdir(parents=True,exist_ok=False)
    w,model,key=load_weight(a.model,dev);h=SwiftHead(w,bits=a.bits,iters=a.fit_iters)
    if a.candidates>h.n:p.error('candidates exceed vocabulary')
    gen=torch.Generator(device=dev).manual_seed(a.seed)
    x=(torch.load(a.hidden,map_location=dev,weights_only=True).half().contiguous() if a.hidden else
       torch.randn((max(a.m),h.k),device=dev,dtype=torch.float16,generator=gen))
    if x.ndim!=2 or x.shape[1]!=h.k or len(x)<max(a.m):p.error('invalid hidden shape')
    backend=HybridBackend(h,a.candidates,selector,a.refiner,a.backend,graph=a.mode=='graph')
    print('Hybrid:',backend.info(),flush=True)
    rows=[]
    for m in a.m:
        z=x[:m].contiguous();c=backend.choose(z,greedy=a.greedy)
        def native():
            y=torch.nn.functional.linear(z,w)
            return y.argmax(dim=1) if a.greedy else y
        timer=(lambda f:graph_us(f,dev,5,3)) if a.mode=='graph' else (lambda f:timed(f,dev,repeats=5,trials=3))
        nu=timer(native);su=timer(lambda:backend.output(z,c,a.greedy))
        row=dict(m=m,backend=c.get('backend','packed'),refiner=c['refiner'],selector=backend.selected_selector(c),rp=c.get('rp'),tile=c.get('tile'),native_us=nu,swift_us=su,speedup=nu/su)
        rows.append(row);print(row,flush=True)
        csvwrite(a.out/'profile.csv',rows);dump(a.out/'selection.json',backend.info())
    dump(a.out/'settings.json',dict(model=model,weight_key=key,bits=a.bits,candidates=a.candidates,mode=a.mode,selector=selector,greedy=a.greedy,synthetic=a.hidden is None,seed=a.seed))

if __name__=='__main__':main()
