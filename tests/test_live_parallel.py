import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from swifthead.benchmarks.eval_worker import collect_routes
from swifthead.benchmarks import live
from swifthead.benchmarks.evaluate import parser
from swifthead.benchmarks.live_candidates import (
    gather_candidates, greedy_candidate, verifier_logits, vocab_partition,
)
from swifthead.benchmarks.live_policy import Policy
from swifthead.sampler import sample_candidates


class LiveParallel(unittest.TestCase):
    def test_padded_shard_has_same_budget_on_all_ranks(self):
        self.assertEqual(vocab_partition(13, 8, 0, 2, 7), (0, 8, 5))
        self.assertEqual(vocab_partition(13, 8, 1, 2, 7), (8, 5, 5))
        with self.assertRaisesRegex(ValueError, "vocabulary partition"):
            vocab_partition(8, 8, 0, 2, 7)

    def test_greedy_collective_preserves_global_ids_and_ties(self):
        values, ids = greedy_candidate(
            torch.tensor([[3, 3], [1, 2]], dtype=torch.float16),
            torch.tensor([[4, 2], [0, 1]]),
        )
        group = Mock(world_size=2)
        remote_values = torch.tensor([[3], [5]], dtype=torch.float16)
        local_ids = ids.int() + 8
        remote_ids = torch.tensor([[2], [3]], dtype=torch.int32)
        group.all_gather.side_effect = [
            torch.cat([remote_values, values], dim=1),
            torch.cat([remote_ids, local_ids], dim=1),
        ]
        all_values, all_ids = gather_candidates(values, ids, 8, group)
        torch.testing.assert_close(group.all_gather.call_args.args[0], local_ids)
        result = sample_candidates(all_values, all_ids, top_k=1, temperature=0)
        torch.testing.assert_close(result, torch.tensor([2, 3]))

    def test_verifier_rows_keep_their_scores_and_mask_omitted_ids(self):
        values = torch.tensor([[3, 1], [1, 5], [4, 2]], dtype=torch.float16)
        ids = torch.tensor([[0, 3], [2, 4], [3, 2]], dtype=torch.int32)
        logits = verifier_logits(values, ids, 5)
        torch.testing.assert_close(logits.gather(1, ids.long()), values)
        self.assertEqual(logits.argmax(dim=1).tolist(), [0, 4, 3])
        self.assertEqual(int(logits.isneginf().sum()), 9)
        torch.testing.assert_close(logits.float().softmax(1).sum(1), torch.ones(3))

    def test_scheduler_accepts_mixed_draft_lengths_during_decode(self):
        params = NS(temperature=0, seed=None, min_p=0, repetition_penalty=1,
                    frequency_penalty=0, presence_penalty=0, min_tokens=0,
                    logprobs=None, prompt_logprobs=None, n=1)
        policy = Policy(20, .95, 0)
        batch = NS(scheduled_new_reqs=[
            NS(req_id=rid, prompt_token_ids=[1, 2], sampling_params=params)
            for rid in ('a', 'b')],
            scheduled_cached_reqs=NS(req_ids=['a', 'b'], num_computed_tokens=[2, 2],
                                     num_output_tokens=[1, 1]),
            num_scheduled_tokens={'a': 3, 'b': 1},
            scheduled_spec_decode_tokens={'a': [-1, -1]})
        self.assertEqual(policy.update(batch, max_drafts=2), 0)
        batch.scheduled_new_reqs = []
        self.assertEqual(policy.update(batch), 0)
        self.assertEqual(policy.update(batch, max_drafts=2), 2)
        batch.num_scheduled_tokens['a'] = 2
        self.assertEqual(policy.update(batch, max_drafts=2), 0)

    def test_worker_rpc_keeps_per_rank_stats_without_double_counting(self):
        counts = dict(fast_rows=5, fast_verification_rows=3)
        left = dict(info=dict(tp_rank=0, ready=True), counts=counts)
        right = dict(info=dict(tp_rank=1, ready=True), counts=dict(counts))
        llm = NS(collective_rpc=Mock(return_value=[right, left]))
        result = collect_routes(llm, 2, reset=True)
        self.assertEqual(result['counts'], counts)
        self.assertEqual(result['workers'], [left, right])
        llm.collective_rpc.assert_called_once_with('swifthead_route_stats', kwargs={'reset': True})
        right['counts']['fast_rows'] = 4
        with self.assertRaisesRegex(RuntimeError, 'disagree'):
            collect_routes(llm, 2)

    def test_worker_extension_returns_snapshot_and_resets(self):
        from collections import Counter
        with patch.object(live, '_stats', Counter(fast_rows=5)), \
             patch.object(live, '_info', dict(tp_rank=0, ready=True)):
            worker = live.SwiftHeadWorkerExtension()
            snapshot = worker.swifthead_route_stats(reset=True)
            self.assertEqual(snapshot['counts'], {'fast_rows': 5})
            self.assertEqual(snapshot['info'], {'tp_rank': 0, 'ready': True})
            self.assertEqual(worker.swifthead_route_stats()['counts'], {})

    def test_combined_evaluation_arguments(self):
        args = parser().parse_args([
            '--model', 'example/model', '--out', 'results/tp2',
            '--tensor-parallel-size', '2', '--speculative-config',
            '{"method":"ngram","num_speculative_tokens":3}',
        ])
        self.assertEqual(args.tensor_parallel_size, 2)
        self.assertEqual(args.speculative_config['num_speculative_tokens'], 3)
