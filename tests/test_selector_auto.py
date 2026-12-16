import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from swifthead.selection import resolve_selector, candidate_ids
from swifthead.benchmarks.evaluate import parser


class AutoSelectorTests(unittest.TestCase):
    def test_architecture_policy(self):
        mod = SimpleNamespace(top_k=lambda *args: None)
        with patch.dict(sys.modules, {'flashinfer': mod}):
            for sm, expected in [((8,9),'flash'),((9,0),'flash'),((10,0),'flash'),((12,0),'individual'),((12,1),'individual'),((7,5),'individual')]:
                with patch('torch.cuda.get_device_capability', return_value=sm) as cap:
                    self.assertEqual(resolve_selector('auto','cuda:1'),expected)
                    cap.assert_called_once_with(torch.device('cuda:1'))
    def test_missing_flashinfer(self):
        with patch.dict(sys.modules, {'flashinfer': None}), patch('torch.cuda.get_device_capability',return_value=(8,9)):
            self.assertEqual(resolve_selector('auto','cuda:0'),'individual')
    def test_explicit_and_graph(self):
        with patch('torch.cuda.get_device_capability',side_effect=AssertionError('must not probe')):
            self.assertEqual(resolve_selector('auto','cpu'),'individual')
            self.assertEqual(resolve_selector('auto','cuda:0',head_graph=True),'individual')
            for method in ('individual','flash','radix'):
                self.assertEqual(resolve_selector(method,'cuda:0'),method)
    def test_cpu_candidate_ids(self):
        logits=torch.tensor([[1.,4.,3.,2.,100.]])
        ids=candidate_ids(logits,2,4,'auto')
        self.assertEqual(set(ids[0].tolist()),{1,2})
    def test_cli(self):
        p=parser();args=['--model','m','--out','o']
        self.assertEqual(p.parse_args(args).selector,'auto')
        self.assertEqual(p.parse_args(args+['--selector','individual']).selector,'individual')
