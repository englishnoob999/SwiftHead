import unittest
from types import SimpleNamespace as NS
from collections import Counter
import torch
from swifthead.benchmarks.live_runtime import LiveRuntime, coarse_configs, same_candidates, greedy_token
from swifthead.benchmarks.evaluate import parser

class RuntimeTests(unittest.TestCase):
    def test_configs_preserve_family_and_legal_tiles(self):
        h=NS(k=4096)
        for m in (1,2,4,8,16,32):
            cs=list(coarse_configs(h,m))
            self.assertEqual(len(cs),len({tuple(sorted(c.items())) for c in cs}))
            for c in cs:
                if m<=2:
                    self.assertTrue(c['route'].startswith('pop'))
                    if 'reuse' in c['route']:self.assertGreater(c['rp'],1)
                else:
                    self.assertEqual(c['route'],'mma_fp16')
                    self.assertIn(c['tile']//(c['warps']*8),(1,2,4))
        self.assertTrue(all(not c['route'].endswith('shared') for c in coarse_configs(NS(k=65536),1)))
    def test_candidate_pairs(self):
        v=torch.tensor([[1,2,2]],dtype=torch.float16);i=torch.tensor([[3,4,1]])
        self.assertTrue(same_candidates((v,i),(v.flip(1),i.flip(1))))
        self.assertFalse(same_candidates((v,i),(v,i.flip(1))))
        self.assertEqual(greedy_token(v,i).tolist(),[1])
    def test_cli(self):
        a=parser().parse_args(['--model','m','--out','o','--head-graph','--head-autotune','--disable-thinking'])
        self.assertTrue(a.head_graph and a.head_autotune and a.disable_thinking)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_gpu_reuse_and_graph(self):
        from swifthead.head import SwiftHead
        torch.manual_seed(42)
        h=SwiftHead(torch.randn(257,128,device='cuda',dtype=torch.float16),bits=1.25,iters=2)
        x=torch.randn(1,128,device='cuda',dtype=torch.float16)
        for w in (4,8):
            for rp in (2,4):
                for r in ('shared','global'):
                    a=h.coarse(x,route='pop_'+r,warps=w,rp=rp)
                    b=h.coarse(x,route='pop_reuse_'+r,warps=w,rp=rp)
                    self.assertTrue(torch.equal(a.view(torch.int16),b.view(torch.int16)))
        counts=Counter();report={}
        rt=LiveRuntime(h,32,'individual','warp4',graph=True,greedy=True,report=report,counters=counts)
        rt.arm();a=rt(x);rt.freeze()
        y=-x;ref=greedy_token(*h.candidates(y,32));b=rt(y)
        self.assertTrue(torch.equal(b,ref));self.assertEqual(counts['target_graph_rows'],2)
        c=rt.from_hidden(torch.cat((x,y)),torch.tensor([1],device='cuda',dtype=torch.int32))
        self.assertTrue(torch.equal(c,ref));self.assertEqual(counts['target_graph_rows'],3)
        self.assertEqual(len(rt.paths),1);rt(x.expand(2,-1).contiguous())
        self.assertEqual(len(rt.paths),1);self.assertEqual(counts['target_runtime_eager_rows'],2)
        self.assertTrue(report['1']['graph'])
