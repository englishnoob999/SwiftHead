"""Compile and replay the actual old POPC/MMA/refine kernels on a tiny weight-only asset."""
import argparse,torch
from .worker import mixed_logits,top_output,quality_batch

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--selectors',nargs='+',choices=['flash','individual','radix'],default=['individual']);a=p.parse_args()
    if not torch.cuda.is_available():raise SystemExit('CUDA unavailable: smoke NOT run')
    from ..head import SwiftHead
    from ..kernels.warp import extension
    from ..kernels.mma import extension as mma
    from .common import capture
    extension();mma();torch.manual_seed(142)
    with torch.inference_mode():
        w=torch.randn(256,256,device='cuda',dtype=torch.float16)*.05
        h=SwiftHead(w,1.25,iters=2).prepare_mma()
        for m in (1,2,4,8,16):
            x=torch.randn(m,256,device='cuda',dtype=torch.float16)*.1;static=x.clone()
            for c in [('pop_shared',4,2,4),('mma_fp16',4,1,64),('mma_fp16_direct',4,1,64)]:
                ref=h.reference(x,True) if c[0].startswith('pop') else h.tc_reference(x,c[0])
                torch.testing.assert_close(h.coarse(x,*c),ref,atol=.06,rtol=.006)
                for sel in a.selectors:
                    for refine in ('warp4','warp8','tiled'):
                        def fn():
                            z,ids=mixed_logits(h,static,128,c,sel,refine);v,i=top_output(z,20);return v,i,ids,z
                        g,y=capture(fn,x.device)
                        for scale in (1.,2.):
                            static.copy_(x*scale);g.replay();torch.cuda.synchronize();v,i,ids,z=y;gold=static@w.T
                            torch.testing.assert_close(z.gather(1,ids.long()),gold.gather(1,ids.long()),atol=.025,rtol=.004)
                            quality_batch(gold,z,ids,v,i,[(.6,20,.95),(1,0,1)])
                        g.reset();del g,y,v,i,ids,z
            print('PASS M',m,flush=True)
        for bits in (1,1.125,1.25,1.5,2,3):
            h=SwiftHead(w,bits,iters=2)
            for m in (1,2,4,8,16):
                x=torch.randn(m,256,device='cuda',dtype=torch.float16)*.1
                for c in [('triton',4,1,4),('warp_shared',4,2,4),('pop_shared',4,2,4),('pop_global',4,2,4),('pop_reuse_shared',4,4,4),('pop_reuse_global',4,4,4),('pop_multi2',4,2,4),('pop_multi4',4,2,4),('mma_fp16',4,1,64),('mma_fp16_direct',4,1,64)]:
                    ref=h.reference(x,True) if c[0].startswith('pop') else h.tc_reference(x,c[0]) if c[0].startswith('mma') else h.reference(x)
                    torch.testing.assert_close(h.coarse(x,*c),ref,atol=.06,rtol=.006)
                g,y=capture(lambda:h.project(x,128,route='triton',tile=4,selector='individual'),x.device)
                g.replay();torch.cuda.synchronize();z,ids=y
                torch.testing.assert_close(z.gather(1,ids.long()),(x@w.T).gather(1,ids.long()),atol=.025,rtol=.004)
                g.reset();del g,y,z,ids
            print('PASS bitplane',bits,flush=True)
        from ..sampler import sample_candidates,reference_sample
        # New compact CUDA refiner + sampler, including non-power-of-two lists.
        for bits in (1,1.125,1.25,1.5,2,3):
            h=SwiftHead(w,bits,iters=2)
            for m in (1,2,4,8,16):
                x=torch.randn(m,256,device='cuda',dtype=torch.float16)*.1
                u=torch.linspace(.03,.97,m,device='cuda');route='pop_shared' if m<=2 else 'mma_fp16'
                tile=64 if route=='mma_fp16' else 4
                for refiner in ('warp4','warp8','tiled','individual'):
                    def fn():
                        v,i=h.candidates(x,73,route=route,tile=tile,refiner=refiner)
                        return sample_candidates(v,i,top_k=20,uniform=u),v,i
                    g,y=capture(fn,x.device);g.replay();torch.cuda.synchronize();tok,v,i=y
                    torch.testing.assert_close(v,(x@w.T).gather(1,i.long()),atol=.025,rtol=.004)
                    torch.testing.assert_close(tok,reference_sample(v,i,top_k=20,uniform=u),atol=0,rtol=0)
                    g.reset();del g,y,tok,v,i
                print('PASS compact',bits,m,flush=True)
        # Directed ties, negative/positive values and large list route.
        for c in (1,3,31,73,512,4096,8192):
            v=torch.randn(2,c,device='cuda',dtype=torch.float16);i=torch.arange(c,device='cuda').expand(2,-1).contiguous();u=torch.tensor([.137,.831],device='cuda')
            for k,p,t in [(min(c,20),.95,.6),(0,1.,1.),(min(c,2),1.,0.)]:
                tok=sample_candidates(v,i,top_k=k,top_p=p,temperature=t,uniform=u)
                # Large preselection can choose different boundary ties; test against
                # the same selected subset when testing that adapter.
                if c>4096 and k>0:
                    vv,j=v.topk(k,dim=1,sorted=False);ii=i.gather(1,j)
                else:vv,ii=v,i
                torch.testing.assert_close(tok,reference_sample(vv,ii,top_k=k,top_p=p,temperature=t,uniform=u),atol=0,rtol=0)
    print('GPU smoke PASS')
if __name__=='__main__':main()
