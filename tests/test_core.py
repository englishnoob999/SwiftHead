import unittest,tempfile,json
from pathlib import Path
import torch
from swifthead.benchmarks.common import split_indices,sampling_specs,coarse_configs,pareto
from swifthead.benchmarks.worker import read_capture,quality_batch,dense_flash,load_mixed

class Test(unittest.TestCase):
    def test_split(self):
        for m in (1,2,4,8,16):
            a,b=split_indices(384,m,8,64);self.assertFalse(set(sum(a,[]))&set(sum(b,[])))
    def test_config(self):
        for m in (1,2,4,8,16):
            self.assertTrue(coarse_configs('pop',m,4096));self.assertTrue(coarse_configs('mma',m,4096));self.assertTrue(all(c[3]%(c[1]*8)==0 for c in coarse_configs('mma',m,4096)))
    def test_sampling(self):
        self.assertEqual(sampling_specs(['0.6:20:0.95']),[(.6,20,.95)])
        for x in ('0:20:1','1:-1:1','1:20:2','nan:20:1'):
            with self.assertRaises(ValueError):sampling_specs([x])
    def test_tv(self):
        x=torch.tensor([[3,2,1,0]],dtype=torch.float16);v,i=x.topk(2,dim=1);m,q=quality_batch(x,x,i,v,i,[(1,0,1)])
        self.assertEqual(q[0]['tv'],[0]);self.assertEqual(m['head_bit_bad'],0);self.assertEqual(m['topk_hits'],2)
    def test_approx_vs_truncated(self):
        ref=torch.tensor([[4,3,2,1]],dtype=torch.float16);ids=torch.tensor([[0,2]]);vals=ref.gather(1,ids);z=dense_flash(ids,vals,4);v,i=z.topk(2,dim=1);m,q=quality_batch(ref,z,ids,v,i,[(1,0,1)])
        self.assertEqual(m['candidate_hits'],1);self.assertEqual(m['topk_hits'],1);self.assertGreater(q[0]['tv'][0],0)
        keep=ref.clone();keep[0,3]=0;v,i=keep.topk(2,dim=1);m2,q2=quality_batch(ref,keep,ids,v,i,[(1,0,1)]);self.assertGreater(m2['topk_hits'],m['topk_hits']);self.assertLess(q2[0]['tv'][0],q[0]['tv'][0])
    def test_duplicate(self):
        with self.assertRaises(ValueError):dense_flash(torch.tensor([[1,1]]),torch.ones(1,2,dtype=torch.float16),4)
    def test_capture(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'head_meta.json').write_text(json.dumps(dict(k=4,vocab=6)));(p/'manifest.json').write_text(json.dumps(dict(complete=True,files=['a.pt','b.pt'])))
            for i,name in enumerate(('a.pt','b.pt')):torch.save(dict(hidden=torch.full((2,4),i,dtype=torch.float16),reference=torch.zeros(2,6,dtype=torch.float16),tokens=[1,2]),p/name)
            h,_=read_capture(p);self.assertEqual(h[:,0].tolist(),[0,0,1,1])
    def test_original_asset(self):
        from swifthead import SwiftHead
        from swifthead.assets import save_asset
        import hashlib
        digest=lambda w:hashlib.sha256(w.numpy().tobytes()).hexdigest()
        w=torch.randn(64,128,generator=torch.Generator().manual_seed(65)).half();h=SwiftHead(w,1.25,iters=2);meta=dict(n=64,k=128,vocab=64,sha256_fp16=digest(w))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'asset.pt';save_asset(h,meta,path,'residual',.25,2);z=load_mixed(w,meta,path);x=w[:2];torch.testing.assert_close(z.reference(x),h.reference(x),rtol=0,atol=0)
    def test_pareto(self):
        rows=[dict(m=1,label=l,mean_us=t,method='x',topk_recall=1,top1_match=1) for l,t in [('a',1),('b',2),('c',3)]];q=[dict(m=1,label=l,temperature=1,top_k=0,top_p=1,tv_mean=t) for l,t in [('a',.2),('b',.3),('c',.1)]]
        self.assertEqual([r['pareto'] for r in pareto(rows,q)],[True,False,True])

class TestBitWidths(unittest.TestCase):
    def test_bitplanes_and_correction(self):
        from swifthead import SwiftHead
        from swifthead.assets import save_asset, load_asset
        import hashlib
        w=torch.randn(65,256,generator=torch.Generator().manual_seed(42)).half()
        x=torch.randn(16,256,generator=torch.Generator().manual_seed(123)).half()
        meta=dict(n=65,k=256,vocab=65,sha256_fp16=hashlib.sha256(w.numpy().tobytes()).hexdigest())
        for bits in (1,1.125,1.25,1.5,2,3):
            h=SwiftHead(w,bits,iters=2)
            self.assertEqual(h.weight_bits,bits)
            self.assertEqual(h.packed.numel()*8,h.np*h.k*bits)
            for m in (1,2,4,8,16):
                z,ids=h.project(x[:m],16,route='triton',tail='approximate')
                q=h.reference(x[:m]);mask=torch.ones_like(q,dtype=torch.bool).scatter_(1,ids.long(),False)
                self.assertTrue(torch.equal(z[mask],q[mask]))
                torch.testing.assert_close(z.gather(1,ids.long()),(x[:m]@w.T).gather(1,ids.long()),atol=.025,rtol=.004)
                tr,_=h.project(x[:m],16,route='triton',tail='truncated')
                self.assertTrue(torch.equal(tr.isfinite().sum(1),torch.full((m,),16)))
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'head.pt';save_asset(h,meta,path,'residual',None,2)
                hh=load_asset(w,meta,path);self.assertTrue(torch.equal(h.reference(x),hh.reference(x)))
                with self.assertRaises(ValueError):load_asset(w,{**meta,'sha256_fp16':'wrong'},path)

    def test_flash_adapter_cpu(self):
        from swifthead.benchmarks.clustering import fit
        from swifthead.benchmarks.flashhead import FlashIndex, compact_result
        w=torch.randn(32,128,generator=torch.Generator().manual_seed(42)).half()
        c,ids=fit(w,4,2,16,42)
        self.assertTrue(torch.equal(ids.flatten().sort().values,torch.arange(32)))
        h=FlashIndex(w,c,ids,'fp16')
        x=w[:2];cs=h.select(x,2);selected=h.map[cs].reshape(2,8)
        vals=(x[:,None,:].float()*w[selected].float()).sum(-1).half()
        v,i=compact_result(vals,selected,3,32)
        self.assertEqual(v.shape,(2,3));self.assertTrue(((i[:,:,None]==selected[:,None,:]).any(-1)).all())

if __name__=='__main__':unittest.main()
