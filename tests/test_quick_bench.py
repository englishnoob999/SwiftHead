import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from swifthead.benchmarks.evaluate import parser
from swifthead.benchmarks.eval_worker import warmup_batch_sizes


class QuickBench(unittest.TestCase):
    def test_warmup(self):
        for m in (1,8,32,128,256,1024):
            self.assertEqual(tuple(warmup_batch_sizes(m,quick=True,tune=True)),(m,))
            self.assertEqual(tuple(warmup_batch_sizes(m)),(m,))
            self.assertEqual(tuple(warmup_batch_sizes(m,tune=True)),tuple(range(1,m+1)))
            self.assertEqual(tuple(warmup_batch_sizes(m,graph=True)),tuple(range(1,m+1)))

    def test_cli_opt_in(self):
        args=['--model','example/model','--out','unused']
        self.assertFalse(parser().parse_args(args).quick_bench)
        self.assertTrue(parser().parse_args(args+['--quick-bench']).quick_bench)

    def test_wrapper_arguments(self):
        # Mock only the evaluator/report commands; the wrapper's real JSON and
        # batch/method argument construction still execute.
        project=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); binpath=td/'python3'; calls=td/'calls.jsonl'
            binpath.write_text('#!/usr/bin/env python\nimport os,sys,json,subprocess\n'
                'if sys.argv[1:]==["-"]:\n'
                '    print(json.dumps(dict(method="draft_model",model=os.environ["DRAFT_MODEL"],num_speculative_tokens=int(os.environ["SPEC_TOKENS"]))))\n'
                'else:\n'
                '    with open(os.environ["CALLS"],"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n')
            binpath.chmod(0o755)
            env={**os.environ,'PATH':str(td)+os.pathsep+os.environ['PATH'],'CALLS':str(calls),'QUICK':'1','BATCHES':'1 32 256','OUT':str(td/'out')}
            for k in ('LIMIT','MAX_TOKENS','WARMUP_TOKENS','AUTOTUNE','INCLUDE_NONSPEC','SPEC_METHODS','MODEL_GRAPH','PROFILE_LIVE'):
                env.pop(k,None)
            subprocess.run(['bash',str(project/'scripts/bench_speculative.sh')],env=env,check=True,capture_output=True,text=True)
            rows=[json.loads(l) for l in calls.read_text().splitlines()]
            self.assertEqual(len(rows),4)
            for n,a in zip((1,32,256),rows[:3]):
                self.assertEqual(a[a.index('--limit')+1],str(n))
                self.assertEqual(a[a.index('--batch-size')+1],str(n))
                self.assertEqual(a[a.index('--max-tokens')+1],'128')
                self.assertEqual(a[a.index('--warmup-tokens')+1],'16')
                self.assertEqual(a[a.index('--methods')+1:a.index('--speculative-config')],['stock','swifthead-both'])
                self.assertIn('--quick-bench',a)
                self.assertIn('--allow-model-graph',a)
                self.assertIn('--require-draft-graph',a)
                self.assertNotIn('--head-autotune',a)
            calls.unlink()
            env.update(QUICK='0',BATCHES='8')
            subprocess.run(['bash',str(project/'scripts/bench_speculative.sh')],env=env,check=True,capture_output=True,text=True)
            rows=[json.loads(l) for l in calls.read_text().splitlines()]
            self.assertEqual(len(rows),3)
            for a in rows[:2]:
                self.assertNotIn('--quick-bench',a)
                self.assertIn('--head-autotune',a)
                self.assertEqual(a[a.index('--limit')+1],'32')
                self.assertEqual(a[a.index('--max-tokens')+1],'1024')

if __name__=='__main__':unittest.main()
