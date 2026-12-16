import contextlib
import io
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from swifthead.benchmarks.evaluate import main
from swifthead.benchmarks.live_policy import Policy


class LargeBatch(unittest.TestCase):
    def test_cli_positive_batch(self):
        # Stop at the next validation rule: no model download or GPU needed.
        for n in (1, 16, 32, 64, 65, 128, 256, 1024, 0, -1):
            argv = ['evaluate', '--model', 'example/model', '--out', 'unused',
                    '--batch-size', str(n), '--methods', 'flashhead']
            with self.subTest(n=n), patch('sys.argv', argv), contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                main()
            expected = 'Legacy SIMT E2E is retired' if n >= 1 else '--batch-size must be positive'
            self.assertIn(expected, err.getvalue())

    def test_policy_unbounded_request_count_with_speculation(self):
        p = NS(temperature=0., seed=None, min_p=0, repetition_penalty=1,
               frequency_penalty=0, presence_penalty=0, min_tokens=0,
               logprobs=None, prompt_logprobs=None, n=1)
        for n in (16, 32, 64, 65, 128, 256, 1024):
            for drafts in (0, 3):
                with self.subTest(n=n, drafts=drafts):
                    ids = list(map(str, range(n)))
                    policy = Policy(20, .95, 0.)
                    s = NS(finished_req_ids=[], scheduled_new_reqs=[NS(req_id=i,prompt_token_ids=[1,2],sampling_params=p) for i in ids],
                           scheduled_cached_reqs=NS(req_ids=ids,num_computed_tokens=[2]*n,num_output_tokens=[1]*n),
                           num_scheduled_tokens={i:1+drafts for i in ids},
                           scheduled_spec_decode_tokens={i:[-1]*drafts for i in ids} if drafts else {})
                    self.assertEqual(policy.update(s,max_drafts=drafts),0)
                    s.scheduled_new_reqs=[]
                    self.assertEqual(policy.update(s,max_drafts=drafts), n)
                    # Request count is legal, but the per-request draft contract still holds.
                    s.num_scheduled_tokens[ids[0]] += 1
                    self.assertEqual(policy.update(s,max_drafts=drafts),0)

if __name__=='__main__':unittest.main()
