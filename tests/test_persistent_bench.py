import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from swifthead.benchmarks.graph_plan import bucket_sizes, bucket_for, capture_config
from swifthead.benchmarks.live_runtime import LiveRuntime
from swifthead.benchmarks.evaluate import parser, persistent_jobs
from swifthead.benchmarks.common import dump


class PersistentTests(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(bucket_sizes(256),list(range(1,33))+[64,128,256])
        self.assertEqual(bucket_sizes(7),list(range(1,8)))
        self.assertEqual(bucket_for(3,bucket_sizes(7)),3)
        self.assertIsNone(bucket_for(8,bucket_sizes(7)))
        self.assertEqual(capture_config(256)['decode_cudagraph_capture_request_sizes'],bucket_sizes(256))
        self.assertEqual(len(bucket_sizes(256*4)),37)
        self.assertEqual(bucket_sizes(33),list(range(1,34)))
        self.assertEqual(bucket_for(33,bucket_sizes(256)),64)
        self.assertEqual(bucket_sizes(70)[-2:],[64,70])
        self.assertTrue(all(bucket_for(m,bucket_sizes(256))==m for m in range(1,33)))
        with self.assertRaises(ValueError):bucket_sizes(0)

    def test_padding_prefix_and_accounting(self):
        h=NS();counts=Counter()
        rt=LiveRuntime(h,2,'individual','warp4',graph=True,buckets=[1,2,4],counters=counts)
        static=torch.full((4,2),99.)
        result=(torch.arange(8).reshape(4,2),torch.arange(8).reshape(4,2))
        g=Mock();path=dict(static=static,result=result,graph=g)
        rt.paths[4]=path
        hiddens=torch.arange(12,dtype=torch.float32).reshape(6,2)
        ids=torch.tensor([4,0,3],dtype=torch.int32)
        values,indices=rt.from_hidden(hiddens,ids)
        self.assertTrue(torch.equal(static[:3],hiddens[ids.long()]))
        self.assertEqual(static[3].tolist(),[0,0])
        self.assertEqual(values.shape,(3,2));self.assertEqual(indices.shape,(3,2))
        self.assertEqual(counts['target_graph_rows'],3)
        self.assertEqual(counts['target_graph_capacity_rows'],4)
        g.replay.assert_called_once()

    def test_jobs_load_once_per_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);tasks=[dict(index=i) for i in range(4)]
            dump(root/'tasks.json',tasks)
            a=NS(out=root,persistent_batches=[1,4])
            jobs=[('stock',dict(method='stock')),('swifthead-both_2',dict(method='swifthead-both',bits=2))]
            def fake_run(config):
                cfg=json.loads(Path(config).read_text());r=Path(cfg['root'])
                for m in [1,4]:
                    d=r/f'm{m}';d.mkdir();dump(d/'summary.json',dict(output_tok_s=m*100))
                return 0
            with patch('swifthead.benchmarks.evaluate.run_eval_worker',side_effect=fake_run) as run:
                persistent_jobs(a,dict(persistent_batches=[1,4]),tasks,jobs)
            self.assertEqual(run.call_count,2)
            for m in [1,4]:
                d=root/f'm{m}'
                self.assertTrue((d/'stock'/'summary.json').is_file())
                self.assertTrue(json.loads((d/'manifest.json').read_text())['complete'])
                self.assertEqual(len(json.loads((d/'tasks.json').read_text())),m)

    def test_cli(self):
        a=parser().parse_args(['--model','m','--out','o','--quick-bench','--persistent-batches','1','8','256','--target-head-graph','--allow-model-graph'])
        self.assertEqual(a.persistent_batches,[1,8,256]);self.assertTrue(a.target_head_graph)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_real_bucket_graph(self):
        from swifthead.head import SwiftHead
        from swifthead.benchmarks.live_runtime import same_candidates
        torch.manual_seed(42)
        h=SwiftHead(torch.randn(257,128,device='cuda',dtype=torch.float16),bits=2,iters=2)
        rt=LiveRuntime(h,16,'individual','warp4',graph=True,buckets=[1,2,4,8],counters=Counter())
        rt.prepare_buckets()
        for m in [1,2,3,4,5,8,3]:
            x=torch.randn(m,128,device='cuda',dtype=torch.float16)
            cap=bucket_for(m,rt.buckets)
            padded=torch.zeros(cap,128,device='cuda',dtype=torch.float16);padded[:m].copy_(x)
            ref=tuple(z[:m] for z in h.candidates(padded,16,selector='individual'))
            self.assertTrue(same_candidates(ref,rt(x)))
            self.assertTrue(same_candidates(ref,rt.from_hidden(x,torch.arange(m,device='cuda',dtype=torch.int32))))
        self.assertEqual(len(rt.paths),4)
