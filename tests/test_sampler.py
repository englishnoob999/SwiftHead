import unittest
import torch
from swifthead import SwiftHead, sample_candidates
from swifthead.sampler import reference_sample,sample_dense
from swifthead.benchmarks.metrics import distribution,sorted_logits

class TestCompactSampler(unittest.TestCase):
    def test_ties_and_permutation(self):
        v=torch.tensor([[1,3,3,2]],dtype=torch.float16);ids=torch.tensor([[9,8,4,5]])
        for p in (.01,.95,1.):
            u=torch.tensor([.7]);a=sample_candidates(v,ids,top_k=1,top_p=p,uniform=u)
            self.assertEqual(a.item(),4)
            self.assertEqual(sample_candidates(v,ids,top_k=0,top_p=p,temperature=0.,uniform=u).item(),4)
        self.assertEqual(sample_candidates(v,ids,top_k=0,top_p=.01,uniform=torch.tensor([.99])).item(),4)
    def test_distribution(self):
        v=torch.tensor([[2.,1.,0.,-1.]],dtype=torch.float16).expand(1000,-1);ids=torch.tensor([[3,0,1,2]]).expand_as(v)
        u=(torch.arange(len(v),dtype=torch.float32)+.5)/len(v)
        z=torch.zeros_like(v).scatter_(1,ids,v)
        for k,p,t in [(0,1.,1.),(3,.8,.7),(2,1.,.6)]:
            out=sample_candidates(v,ids,top_k=k,top_p=p,temperature=t,uniform=u)
            freq=out.bincount(minlength=4).float()/len(v)
            gold=distribution(sorted_logits(z[:1]),t,k,p)[0]
            torch.testing.assert_close(freq,gold,atol=.002,rtol=0)
            self.assertTrue(torch.equal(out,sample_dense(z,top_k=k,top_p=p,temperature=t,uniform=u)))
    def test_compact_head(self):
        gen=torch.Generator().manual_seed(42);w=torch.randn(64,256,generator=gen).half();x=torch.randn(16,256,generator=gen).half()
        for bits in (1,1.125,1.25,1.5,2,3):
            h=SwiftHead(w,bits,iters=2)
            for m in (1,2,4,8,16):
                z,i=h.candidates(x[:m],32,route='triton');dense,old=h.project(x[:m],32,route='triton',tail='truncated')
                self.assertTrue(torch.equal(i,old));self.assertTrue(torch.equal(z,dense.gather(1,i.long())))
                u=torch.linspace(.01,.99,m);sample=h.sample(x[:m],32,route='triton',top_k=20,uniform=u)
                self.assertTrue(torch.equal(sample,reference_sample(z,i,uniform=u)))
                self.assertTrue(((sample[:,None]==i).any(1)).all())
        with self.assertRaises(ValueError):h.sample(x[:1],8,top_k=20)
    def test_invalid(self):
        v=torch.zeros(1,3,dtype=torch.float16);i=torch.arange(3).view(1,3)
        for kw in ({'top_k':4},{'top_k':1,'temperature':float('nan')},{'top_k':1,'top_p':0},{'top_k':1,'uniform':torch.zeros(2)}):
            with self.assertRaises(ValueError):sample_candidates(v,i,**kw)

if __name__=='__main__':unittest.main()
