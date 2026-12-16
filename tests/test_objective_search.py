import unittest
import torch
from swifthead import SwiftHead
from swifthead.assets import norm_importance
from swifthead.quantization import scores
from swifthead.benchmarks.run import parser

class TestObjectiveSearch(unittest.TestCase):
    def setUp(self):
        self.w=torch.randn(67,256,generator=torch.Generator().manual_seed(42)).half()*.03
        self.gamma=torch.linspace(.1,3,256)
    def test_exponents(self):
        for q in range(5):
            imp=norm_importance(self.gamma,q)
            expected=(self.gamma/self.gamma.max()).pow(q).clamp_min(1e-8)
            torch.testing.assert_close(imp,expected/expected.mean())
    def test_legacy(self):
        imp=norm_importance(self.gamma)
        a=SwiftHead(self.w,1.25,importance=imp,iters=3)
        b=SwiftHead(self.w,1.25,importance=imp,allocation_importance=imp,loss_p=2,iters=3)
        for name,t in a.named_buffers():torch.testing.assert_close(t,getattr(b,name),rtol=0,atol=0)
    def test_all_objectives(self):
        for p in (2,3,4):
            for bits in (1,1.125,1.25,1.5,2,3):
                imp=norm_importance(self.gamma,3)
                a=norm_importance(self.gamma,1)
                h=SwiftHead(self.w,bits,importance=imp,allocation_importance=a,loss_p=p,iters=3)
                self.assertTrue(bool(torch.isfinite(h.reference(self.w[:2])).all()))
                self.assertEqual(h.weight_bits,bits)
                if len(h.bs)==2:
                    idx=scores(self.w,'residual',3,importance=a,fit_importance=imp,loss_p=p).argsort(descending=True,stable=True)[:h.ks[1]].sort().values
                    torch.testing.assert_close(h.indices[-h.ks[1]:].long(),idx)
    def test_parser(self):
        a=parser().parse_args(['--model','a/b','--out','x','--importance','rmsnorm','--loss-p','3','--norm-q','0','--alloc-q','4'])
        self.assertEqual((a.loss_p,a.norm_q,a.alloc_q),(3,0,4))
