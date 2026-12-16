"""Native Humming packed-GEMM feasibility study, no vLLM or dense FP8 weights.
Same SwiftHead codes: offset-binary + affine correction, or one extra storage bit.
Humming's own input quantization and GEMM are timed separately.
"""
import argparse
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import torch
from ..head import SwiftHead
from ..selection import candidate_ids, compact_rescore, resolve_selector
from .common import csvwrite, dump
from .profile_large_m import load_weight, configs, graph_us
from .live_runtime import timed, greedy_token


def unpack_codes(p, bits, k):
    """Match SwiftHead.reference: plane-major signed odd integer codebook."""
    p = p.reshape(len(p), bits, k // 8)
    q = torch.zeros((len(p), k), device=p.device, dtype=torch.int16)
    for i in range(bits):
        z = torch.stack([(p[:, i] >> s) & 1 for s in range(8)], dim=-1)
        q += (z.reshape(len(p), k).to(torch.int16) * 2 - 1) * (1 << i)
    return q


def quality(ids, values, reference, native_winner):
    """Candidate containment vs FP16 dense, not task accuracy. Ties use torch.topk."""
    sorted_ids = ids.long().sort(dim=-1).values
    ref = reference.long().contiguous()
    j = torch.searchsorted(sorted_ids, ref)
    found = (j < ids.shape[1]) & (sorted_ids.gather(1, j.clamp(max=ids.shape[1]-1)) == ref)
    winner = greedy_token(values, ids)
    return dict(recall_topk=float(found.float().mean()),
                full_topk=float(found.all(1).float().mean()),
                top1_containment=float((ids == native_winner[:, None]).any(1).float().mean()),
                refined_top1_match=float((winner == native_winner).float().mean()))


def encode_odd(q, bits, encoding):
    if encoding == 'affine':
        # Humming unsigned code c -> c-2**(b-1). q=2*(c-mid)+1.
        return ((q.to(torch.int32)+(1<<bits)-1)//2).contiguous(), bits, 2
    if encoding == 'wide':
        return (q.to(torch.int32)+(1<<bits)).contiguous(), bits+1, 1
    raise ValueError(encoding)


class Projection:
    def __init__(self, h, activation, encoding, chunk=2048):
        from humming import ops
        from humming.layer import HummingLayer
        from humming.forward import may_quant_input
        self.quant = may_quant_input
        self.activation, self.encoding = activation, encoding
        self.parts = []
        if h.g != 1 or h.group_sizes != [h.n] or not torch.equal(h.mapping[:h.n].long(), torch.arange(h.n,device=h.fp16.device)):
            raise ValueError('only contiguous vocabulary group supported')
        pk=pb=0
        self.bytes=0
        for j,(k,bits) in enumerate(zip(h.ks,h.bs)):
            storage = bits + int(encoding == 'wide')
            if k*storage%32: raise ValueError('packing alignment')
            alpha=h.scales[:h.n,j].contiguous()
            beta=h.beta[0,pk:pk+k].contiguous()
            if not torch.isfinite(alpha).all() or not torch.isfinite(beta).all(): raise ValueError('invalid scales')
            layer=HummingLayer(shape_n=h.n,shape_k=k,
                weight_config={'dtype':f'int{storage}', 'group_size':0},
                input_config={'dtype':{'fp16':'float16','fp8':'float8e4m3','int8':'int8'}[activation]},
                pad_n_to_multiple=128,pad_k_to_multiple=128,torch_dtype=torch.float16).to(h.fp16.device)
            if layer.weight.shape != (h.n,k*storage//32) or layer.weight.dtype != torch.int32:
                raise RuntimeError(f'unexpected Humming weight layout {layer.weight.shape} {layer.weight.dtype}')
            scale=(alpha.float()*(2 if encoding=='affine' else 1)).half().reshape(-1,1)
            if layer.weight_scale.shape != scale.shape: raise RuntimeError('unexpected channel scale layout')
            if not torch.isfinite(scale).all(): raise ValueError('scale overflow')
            # Verify exact repacking using official unpacker on each chunk (no refit).
            sz=bits*k//8
            for lo in range(0,h.n,chunk):
                hi=min(lo+chunk,h.n)
                q=unpack_codes(h.packed[lo:hi,pb:pb+sz],bits,k)
                c,_,_=encode_odd(q,bits,encoding)
                packed=ops.pack_weight(c,storage)
                if lo == 0:
                    # Official dequantizer must implement offset-binary before transform.
                    d=layer.weight_schema.dequant_tensors({'weight':packed,'weight_scale':scale[lo:hi]})
                    if encoding=='affine': d=d+alpha[lo:hi,None].float()
                    expected=q.float()*alpha[lo:hi,None].float()
                    if not torch.equal(d.float(),expected): raise RuntimeError('Humming pretransform codebook mismatch')
                layer.weight[lo:hi].copy_(packed)
            layer.weight_scale.copy_(scale)
            layer.transform()
            if layer.humming_config.a_dtype.num_bits != (16 if activation=='fp16' else 8):
                raise RuntimeError('unexpected Humming activation dtype')
            if layer.humming_config.b_dtype.num_bits != storage:
                raise RuntimeError('unexpected Humming storage width')
            self.bytes+=sum(p.numel()*p.element_size() for p in layer.parameters())
            self.parts.append((layer,alpha,beta,h.indices[pk:pk+k].long().contiguous() if len(h.ks)>1 else None))
            pk+=k;pb+=sz
    def convert(self,x):
        result=[]
        for layer,_,beta,indices in self.parts:
            z=x if indices is None else x.index_select(1,indices)
            z=(z.float()*beta.float()).half().contiguous()
            a,s=self.quant(layer.humming_config,z)
            if self.activation=='fp8' and a.dtype!=torch.float8_e4m3fn: raise RuntimeError(f'expected E4M3, got {a.dtype}')
            if self.activation=='int8' and a.dtype!=torch.int8: raise RuntimeError(f'expected INT8, got {a.dtype}')
            if self.activation!='fp16' and (s is None or s.numel()!=len(x)): raise RuntimeError('expected per-token quant scale')
            result.append((a,s))
        return result
    def gemm(self,converted):
        return [layer(a,input_scale=s) for (layer,_,_,_),(a,s) in zip(self.parts,converted)]
    def finish(self,outputs,converted):
        result=None
        for y,(_,alpha,_,_),(a,s) in zip(outputs,self.parts,converted):
            if self.encoding=='affine':
                # Correction must use the actual dequantized input, not original FP16.
                v=a.float().sum(dim=1,keepdim=True)
                if s is not None: v=v*s.float().reshape(-1,1)
                y=y.float()+v*alpha.float().reshape(1,-1)
            if result is None: result=y
            else: result=result.float()+y.float()
        return result.half().contiguous()
    def __call__(self,x):
        c=self.convert(x);return self.finish(self.gemm(c),c)
    def verify(self,h,x):
        # Small sampled vocabulary reference, same quantized activations, original codes.
        c=self.convert(x[:min(4,len(x))]);out=self.finish(self.gemm(c),c)
        n=min(256,h.n); ref=torch.zeros((len(out),n),device=x.device)
        pk=pb=0
        for j,((k,b),(a,s)) in enumerate(zip(zip(h.ks,h.bs),c)):
            z=a.float()
            if s is not None:z=z*s.float().reshape(-1,1)
            q=unpack_codes(h.packed[:n,pb:pb+b*k//8],b,k).float()
            ref+=(z@q.T)*h.scales[:n,j].float()
            pk+=k;pb+=b*k//8
        d=(out[:,:n].float()-ref).abs()
        rel=float(d.square().mean().sqrt()/ref.square().mean().sqrt().clamp_min(1e-8))
        if not torch.isfinite(out).all() or rel>0.025: raise RuntimeError(f'Humming numeric preflight failed: relative RMSE={rel}')
        return rel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--bits',type=float,choices=[1,1.125,1.25,1.5,2,3],default=2)
    p.add_argument('--candidates',type=int,nargs='+',default=[512]);p.add_argument('--m',type=int,nargs='+',default=[1,32,64,128,256,512,1024])
    p.add_argument('--activation',nargs='+',choices=['fp16','fp8','int8'],default=['fp16','fp8'])
    p.add_argument('--encoding',nargs='+',choices=['affine','wide'],default=['affine','wide'])
    p.add_argument('--selector',choices=['individual','auto','flash','radix'],default='individual')
    p.add_argument('--mode',choices=['graph','eager'],default='graph');p.add_argument('--sweep',action='store_true')
    p.add_argument('--fit-iters',type=int,default=6);p.add_argument('--reference-topk',type=int,default=100)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--hidden',type=Path)
    p.add_argument('--repeats',type=int,default=5);p.add_argument('--trials',type=int,default=3)
    p.add_argument('--skip-packed',action='store_true')
    a=p.parse_args()
    if min(*a.m,*a.candidates,a.reference_topk,a.fit_iters,a.repeats,a.trials)<1 or max(a.m)>65535:p.error('invalid geometry')
    if not torch.cuda.is_available():p.error('CUDA required')
    dev=torch.device('cuda',torch.cuda.current_device());sm=torch.cuda.get_device_capability(dev)
    if 'fp8' in a.activation and sm<(8,9):p.error('FP8 requires SM89+')
    if a.mode=='graph' and a.selector=='flash':p.error('use individual selector for graph')
    import humming
    try: ver=version('humming-kernels')
    except PackageNotFoundError: ver='unknown'
    selector=resolve_selector(a.selector,dev,head_graph=a.mode=='graph')
    a.out.mkdir(parents=True,exist_ok=False)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    settings.update(humming_version=ver,humming_path=humming.__file__,sm=list(sm),device=torch.cuda.get_device_name(dev),selector=selector,torch_version=str(torch.__version__))
    dump(a.out/'settings.json',settings)
    def measure(fn): return graph_us(fn,dev,a.repeats,a.trials) if a.mode=='graph' else timed(fn,dev,repeats=a.repeats,trials=a.trials)
    rows=[]
    with torch.inference_mode():
        w,model,key=load_weight(a.model,dev);n,k=w.shape
        if max(*a.candidates,a.reference_topk)>n:p.error('budget exceeds vocabulary')
        h=SwiftHead(w,bits=a.bits,iters=a.fit_iters)
        if a.hidden:
            x=torch.load(a.hidden,map_location='cpu',weights_only=True)
            if isinstance(x,dict):x=x['hidden']
            if x.ndim!=2 or x.shape[1]!=k or len(x)<max(a.m):raise ValueError('hidden geometry')
            xall=x[:max(a.m)].to(dev,dtype=torch.float16).contiguous()
        else:xall=torch.randn((max(a.m),k),device=dev,dtype=torch.float16,generator=torch.Generator(device=dev).manual_seed(a.seed))
        if not torch.isfinite(xall).all():raise ValueError('nonfinite hidden')
        settings.update(model_snapshot=model,weight_key=key,vocab=n,hidden_size=k,hidden_kind='provided' if a.hidden else 'synthetic_normal');dump(a.out/'settings.json',settings)
        # One Humming layer at a time to limit VRAM. Baseline measured once per M.
        baseline={}
        for m in sorted(set(a.m)):
            x=xall[:m];f=lambda:torch.nn.functional.linear(x,w)
            native=measure(f);native_top1=measure(lambda:f().argmax(-1));q=f();ref=q.topk(a.reference_topk).indices;win=q.argmax(-1);del q
            baseline[m]=(native,native_top1,ref,win)
        def run(m,name,act,enc,coarse,proj,config,known=None):
            x=xall[:m];native,native_top1,ref,win=baseline[m]
            cast=gemm=post=None
            if proj is not None:
                c=proj.convert(x);y=proj.gemm(c)
                cast=measure(lambda:proj.convert(x));gemm=measure(lambda:proj.gemm(c));post=measure(lambda:proj.finish(y,c))
                del y,c
            cus=measure(coarse) if known is None else known
            q=coarse()
            if not torch.isfinite(q).all():raise RuntimeError('nonfinite coarse')
            for budget in sorted(set(a.candidates)):
                ids=candidate_ids(q,budget,n,selector);values=compact_rescore(x,w,ids,'warp4')
                stats=quality(ids,values,ref,win)
                def full():
                    c=candidate_ids(coarse(),budget,n,selector)
                    return compact_rescore(x,w,c,'warp4'),c
                su=measure(full);tu=measure(lambda:greedy_token(*full()))
                row=dict(m=m,method=name,activation=act,encoding=enc,bits=a.bits,candidates=budget,selector=selector,mode=a.mode,native_us=native,native_top1_us=native_top1,convert_us=cast,gemm_us=gemm,epilogue_us=post,coarse_us=cus,select_us=measure(lambda:candidate_ids(q,budget,n,selector)),refine_us=measure(lambda:compact_rescore(x,w,ids,'warp4')),swift_us=su,swift_top1_us=tu,head_speedup=native/su,top1_speedup=native_top1/tu,stored_weight_bits=a.bits if proj is None else a.bits+int(enc=='wide'),humming_parameter_bytes=None if proj is None else proj.bytes,**config,**stats)
                rows.append(row);csvwrite(a.out/'profile.csv',rows)
                print(f'M={m:4} {name}/{act}/{enc} C={budget} native={native:.1f} cast={cast} gemm={gemm} post={post} coarse={cus:.1f} select={row["select_us"]:.1f} refine={row["refine_us"]:.1f} swift={su:.1f} us head={native/su:.3f}x top1={native_top1/tu:.3f}x recall={stats["recall_topk"]:.4f} top1cov={stats["top1_containment"]:.4f} match={stats["refined_top1_match"]:.4f}',flush=True)
        if not a.skip_packed:
            for m in sorted(set(a.m)):
                x=xall[:m];best=None
                for cfg in configs(m,a.sweep):
                    if cfg['refiner']!='warp4':continue
                    kw={key:v for key,v in cfg.items() if key!='refiner'}
                    t=measure(lambda:h.coarse(x,**kw))
                    if best is None or t<best[0]:best=(t,kw)
                run(m,'packed','existing','existing',lambda:h.coarse(x,**best[1]),None,best[1],best[0])
        for enc in dict.fromkeys(a.encoding):
            for act in dict.fromkeys(a.activation):
                print(f'Preparing Humming {enc}/{act} ...',flush=True)
                proj=Projection(h,act,enc);err=proj.verify(h,xall)
                print(f'preflight relative RMSE={err:.6g}, parameter bytes={proj.bytes}',flush=True)
                for m in sorted(set(a.m)):
                    x=xall[:m];run(m,'humming',act,enc,lambda:proj(x),proj,{'preflight_rel_rmse':err})
                del proj
        dump(a.out/'manifest.json',{'complete':True,'rows':len(rows)})

if __name__=='__main__':main()
