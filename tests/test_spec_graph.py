import unittest
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import torch
from swifthead.benchmarks import live
from swifthead.benchmarks.live_draft import DraftGraphCounter, bind_draft_sampler, bind_decode_padding
from swifthead.benchmarks.evaluate import parser

class FakeDrafter:
    def sample_draft(self, hidden_states, sample_src_positions, idx_mapping,
                     temperature, seeds, draft_step, draft_logits,
                     spec_step_idx=0, num_steps=1):
        raise AssertionError('graph route must not use stock sampler')

class SpecGraphTest(unittest.TestCase):
    def test_graph_counter_snapshot_reset(self):
        with torch.inference_mode():
            c=DraftGraphCounter('cpu'); c.record(2); c.record(3)
        with patch.object(live,'_draft_graph_counters',[c]), patch.object(live,'_stats',Counter(draft_head_seen_rows=1,draft_head_fast_rows=1)):
            a=live.worker_stats(None); self.assertEqual(a['counts']['draft_head_fast_rows'],6)
            self.assertEqual(a['counts']['draft_graph_rows'],5)
            self.assertEqual(live.worker_stats(None)['counts'],a['counts'])
            self.assertEqual(live.worker_stats(None,reset=True)['counts'],a['counts'])
            self.assertEqual(live.worker_stats(None)['counts'],{})
    def test_graph_dispatch(self):
        x=torch.zeros(2,32,dtype=torch.float16)
        head=NS(n=8,k=32,fp16=x,candidates=Mock(return_value=(torch.tensor([[1,3],[4,2]],dtype=torch.float16),torch.tensor([[1,2],[3,4]],dtype=torch.int32))))
        c=DraftGraphCounter('cpu');counts=Counter();d=FakeDrafter()
        bind_draft_sampler(d,head,2,'individual','warp4',0,None,counts,graph_counter=c)
        args=(x,None,torch.tensor([0,1]),None,None,None)
        self.assertEqual(d.sample_draft(*args,None).tolist(),[2,3]);self.assertEqual(counts['draft_eager_rows'],2)
        with patch.object(torch.Tensor,'is_cuda',new_callable=lambda:property(lambda self:True)), patch('torch.cuda.is_current_stream_capturing',return_value=True),patch('swifthead.benchmarks.live_draft.graph_draft_argmax',return_value=torch.tensor([2,3])):
            self.assertEqual(d.sample_draft(*args,None).tolist(),[2,3])
        self.assertEqual(c.snapshot()['draft_graph_rows'],2)
        self.assertEqual(counts['draft_head_fast_rows'],2)
        with self.assertRaisesRegex(RuntimeError,'sampling contract'):d.sample_draft(*args,object())
    def test_padding_guard_preserves_real_ids_and_counts_invalid_padding(self):
        c=DraftGraphCounter('cpu')
        token=torch.tensor([151935,-1,12,151936])
        mapping=torch.tensor([0,-1,7,-1])
        self.assertEqual(c.guard_tokens(token,mapping,151936).tolist(),[151935,0,12,0])
        self.assertEqual(c.snapshot(reset=True),dict(draft_padding_rows=2,draft_padding_invalid_ids=2))
        self.assertEqual(c.snapshot(),{})
        for invalid in (-1,151936):
            with self.assertRaisesRegex(RuntimeError,'invalid active draft proposal'):
                c.guard_tokens(torch.tensor([invalid]),torch.tensor([0]),151936)
        self.assertEqual(c.snapshot()['draft_active_invalid_ids'],2)

    def test_initial_decode_padding_does_not_change_active_ids(self):
        class Drafter:
            def __init__(self):self.input_buffers=NS(input_ids=torch.arange(12))
            def _prepare_decode_inputs(self,input_batch,num_rejected,num_reqs,skip_attn,batch_desc):
                self.input_buffers.input_ids[:8].copy_(torch.tensor([8,9,10,11,12,13,14,-1]))
        d=Drafter();bind_decode_padding(d)
        d._prepare_decode_inputs(None,None,7,False,NS(num_tokens=8))
        self.assertEqual(d.input_buffers.input_ids.tolist(),[8,9,10,11,12,13,14,0,8,9,10,11])

    def test_cli(self):
        a=parser().parse_args(['--model','a','--out','b','--draft-selector','individual','--require-draft-graph','--allow-model-graph'])
        self.assertTrue(a.require_draft_graph and a.allow_model_graph); self.assertEqual(a.draft_selector,'individual')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_real_capture_counter_and_draft(self):
        from swifthead.head import SwiftHead
        from swifthead.benchmarks.live_draft import graph_draft_argmax
        torch.manual_seed(42)
        w=torch.randn(257,128,device='cuda',dtype=torch.float16);x=torch.randn(1,128,device='cuda',dtype=torch.float16)
        h=SwiftHead(w,bits=1,iters=2);c=DraftGraphCounter('cuda');counts=Counter();d=FakeDrafter()
        bind_draft_sampler(d,h,16,'individual','warp4',0,None,counts,graph_counter=c)
        mapping=torch.zeros(1,device="cuda",dtype=torch.long)
        def sample(z):return d.sample_draft(z,None,mapping,None,None,None,None)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):sample(x);sample(x)
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        counts.clear();g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):out=sample(x)
        c.snapshot(reset=True);g.replay();g.replay()
        self.assertEqual(c.snapshot()['draft_graph_rows'],2)
        self.assertTrue(torch.equal(out,graph_draft_argmax(h,x,16,'individual','warp4')))
        mapping.fill_(-1);g.replay();self.assertEqual(out.item(),0)
        self.assertEqual(c.snapshot()['draft_padding_rows'],1)
