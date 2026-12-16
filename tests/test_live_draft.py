import unittest
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch

from swifthead.benchmarks.eval_worker import speculative_counts
from swifthead.benchmarks.evaluate import parser
from swifthead.benchmarks.live_draft import bind_draft_sampler, draft_argmax


class FakeDrafter:
    def sample_draft(self, hidden_states, sample_src_positions, idx_mapping,
                     temperature, seeds, draft_step, draft_logits,
                     spec_step_idx=0, num_steps=1):
        self.stock_args = (sample_src_positions, idx_mapping, temperature, seeds,
                           draft_step, draft_logits, spec_step_idx, num_steps)
        return torch.zeros(len(hidden_states), dtype=torch.long)


class LiveDraft(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros(2, 32, dtype=torch.float16)
        self.scores = torch.tensor([[6, 6, 0], [1, 3, 2]], dtype=torch.float16)
        self.ids = torch.tensor([[6, 2, 4], [1, 3, 5]], dtype=torch.int32)
        self.head = NS(k=32, fp16=self.x, candidates=Mock(return_value=(self.scores, self.ids)))

    def test_bound_drafter_replaces_greedy_and_preserves_stock_dispatch(self):
        drafter = FakeDrafter()
        counts = Counter()
        bind_draft_sampler(drafter, self.head, 3, 'individual', 'warp4', 0, None, counts)
        args = (self.x, object(), object(), object(), object(), object())
        tokens = drafter.sample_draft(*args, None, spec_step_idx=1, num_steps=2)
        self.assertEqual(tokens.tolist(), [2, 3])
        self.assertEqual(tokens.dtype, torch.int64)
        self.head.candidates.assert_called_once_with(self.x, 3, selector='individual', refiner='warp4')
        self.assertFalse(hasattr(drafter, 'stock_args'))
        cache = object()
        tokens = drafter.sample_draft(*args, cache, spec_step_idx=2, num_steps=4)
        self.assertEqual(tokens.tolist(), [0, 0])
        self.assertEqual(drafter.stock_args, (*args[1:], cache, 2, 4))
        self.assertEqual(counts, Counter(draft_head_seen_rows=4, draft_head_fast_rows=2,
                                         draft_head_stock_rows=2))

    def test_draft_tp_gathers_only_one_pair_per_rank(self):
        local = torch.tensor([[6, 100002], [3, 100003]], dtype=torch.float32)
        remote = torch.tensor([[6, 2], [1, 3]], dtype=torch.float32)
        group = NS(world_size=2, all_gather=Mock(return_value=torch.cat([remote, local], dim=1)))
        tokens = draft_argmax(self.head, self.x, 3, 'individual', 'warp4', 100000, group)
        torch.testing.assert_close(group.all_gather.call_args.args[0], local)
        self.assertEqual(group.all_gather.call_args.kwargs, {'dim': 1})
        self.assertEqual(tokens.tolist(), [2, 100003])

    def test_cli_distinguishes_draft_target_and_both(self):
        args = parser().parse_args([
            '--model', '/models/target', '--out', 'results/draft',
            '--methods', 'stock', 'swifthead', 'swifthead-draft', 'swifthead-both',
            '--draft-bits', '1.125', '--draft-candidates', '128',
            '--speculative-config', '{"method":"draft_model","model":"/models/draft","num_speculative_tokens":3}',
        ])
        self.assertEqual(args.methods, ['stock', 'swifthead', 'swifthead-draft', 'swifthead-both'])
        self.assertEqual((args.draft_bits, args.draft_candidates), (1.125, 128))
        self.assertEqual(args.speculative_config['model'], '/models/draft')

    def test_speculative_counters_are_collected_for_stock_and_swifthead(self):
        metrics = [NS(name='vllm:spec_decode_'+name, value=count) for name, count in
                   [('num_drafts', 5), ('num_draft_tokens', 11),
                    ('num_accepted_tokens', 6), ('num_accepted_tokens', 3)]]
        metrics.append(NS(name='vllm:spec_decode_num_accepted_tokens_per_pos', values=[8, 1]))
        self.assertEqual(speculative_counts(metrics),
                         dict(spec_draft_steps=5, spec_proposed_tokens=11, spec_accepted_tokens=9))
