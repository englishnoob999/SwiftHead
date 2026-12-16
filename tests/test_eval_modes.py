import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from safetensors.torch import save_file
from swifthead.benchmarks.tasks import boxed,score,format_row
from swifthead.benchmarks.live_policy import Policy,safe
from swifthead.benchmarks.prompts import prompt_bank
from swifthead.benchmarks.prepare_capture import prepare
from swifthead.benchmarks.worker import read_capture
from swifthead.benchmarks.run import parser

class EvaluationModes(unittest.TestCase):
    def test_gsm8k(self):
        self.assertEqual(score('gsm8k','Work...\n#### 1,200.00','1200'),('1,200.00',True))
        self.assertFalse(score('gsm8k','I guessed 7','7')[1])
        self.assertEqual(format_row('gsm8k',{'question':'1+2?','answer':'Work\n#### 3'},0)['gold'],'3')
    def test_math500(self):
        self.assertEqual(boxed(r'\boxed{1} then \boxed{\frac{3}{4}}'),r'\frac{3}{4}')
        self.assertTrue(score('math500',r'Thus \boxed{\frac{3}{4}}','0.75')[1])
        self.assertFalse(score('math500',r'\boxed{2}','3')[1])
    def test_mmlu(self):
        self.assertTrue(score('mmlu-pro','Final answer: (B)','B')[1])
        self.assertFalse(score('mmlu-pro','A then B','B')[1])
        r=format_row('mmlu-pro',{'question':'Which?','options':['one','two'],'answer':'B'},3)
        self.assertIn('B. two',r['prompt'])
    def test_prompts(self):
        b=prompt_bank();self.assertGreaterEqual(len(b),16);self.assertEqual(len(b),len(set(b)))
    def test_optional_capture(self):
        a=parser().parse_args(['--model','example/model','--out','results/test']);self.assertIsNone(a.capture)
    def test_synthetic_cache_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);model=root/'model';model.mkdir()
            (model/'config.json').write_text(json.dumps(dict(vocab_size=8,hidden_size=32)))
            save_file({'lm_head.weight':torch.ones(8,32,dtype=torch.float16)},model/'model.safetensors')
            cap=prepare(model,'synthetic',rows=8,root=root/'captures')
            h,meta=read_capture(cap);self.assertEqual(tuple(h.shape),(8,32));self.assertEqual(meta['n'],8)
            with patch('subprocess.run',side_effect=AssertionError('must reuse')):
                self.assertEqual(prepare(model,'synthetic',rows=8,root=root/'captures'),cap)
            (cap/'manifest.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'Incomplete capture'):prepare(model,'synthetic',rows=8,root=root/'captures')
    def test_decode_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'head_meta.json').write_text(json.dumps(dict(k=32)))
            torch.save(dict(hidden=torch.ones(2,32,dtype=torch.float16)),root/'decode.pt')
            (root/'manifest.json').write_text(json.dumps(dict(kind='swifthead_decode_v1',complete=True,rows=2,files=['decode.pt'])))
            h,_=read_capture(root);self.assertEqual(tuple(h.shape),(2,32))
    def test_scheduler(self):
        p=NS(top_k=20,top_p=.95,temperature=.6,seed=42,min_p=0,repetition_penalty=1,frequency_penalty=0,presence_penalty=0,min_tokens=0,logprobs=None,prompt_logprobs=None,n=1)
        self.assertTrue(safe(p,20,.95,.6));p.repetition_penalty=1.2;self.assertFalse(safe(p,20,.95,.6));p.repetition_penalty=1
        policy=Policy(20,.95,.6)
        sch=NS(finished_req_ids=[],scheduled_new_reqs=[NS(req_id='r',prompt_token_ids=[1,2],sampling_params=p)],scheduled_cached_reqs=NS(req_ids=[],num_computed_tokens=[],num_output_tokens=[]),num_scheduled_tokens={'r':2},scheduled_spec_decode_tokens={})
        self.assertEqual(policy.update(sch),0)
        sch.scheduled_new_reqs=[];sch.scheduled_cached_reqs=NS(req_ids=['r'],num_computed_tokens=[2],num_output_tokens=[1]);sch.num_scheduled_tokens={'r':1}
        self.assertEqual(policy.update(sch),1)
        sch.scheduled_spec_decode_tokens={'r':[3]};self.assertEqual(policy.update(sch),0)
        p.temperature=0.;p.top_k=-1;p.top_p=1.;self.assertTrue(safe(p,20,.95,0.))

if __name__=='__main__':unittest.main()
