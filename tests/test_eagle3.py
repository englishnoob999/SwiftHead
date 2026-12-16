"""CPU contract checks; actual vLLM graphs must be qualified on GPU."""
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import Mock
import torch
import pytest
from swifthead.benchmarks.live_draft import (
    eagle_target_ids, map_draft_tokens, bind_draft_sampler, DraftGraphCounter,
)
from swifthead.benchmarks.evaluate import parser


def test_d2t_offsets_and_bad_indices():
    # Non-monotonic mapping and IDs above the draft vocabulary.
    d2t = torch.tensor([9, 2, 15, -2], dtype=torch.long)
    ids = eagle_target_ids(d2t, 4, 20, 'cpu')
    assert ids.tolist() == [9, 3, 17, 1]
    assert map_draft_tokens(torch.tensor([2, 0, -1, 2147483647, 3]), ids).tolist() == [17, 9, -1, -1, 1]
    assert eagle_target_ids(None, 4, 4, 'cpu').tolist() == [0, 1, 2, 3]
    for offsets in (None, torch.tensor([0, -1, 0, 0]), torch.tensor([20,0,0,0]), d2t.int()):
        with pytest.raises(ValueError): eagle_target_ids(offsets, 4, 20, 'cpu')


class Drafter:
    def sample_draft(self, hidden_states, sample_src_positions, idx_mapping,
                     temperature, seeds, draft_step, draft_logits,
                     spec_step_idx=0, num_steps=1):
        return torch.full((len(hidden_states),), 18, dtype=torch.long)


@pytest.mark.parametrize('graph', [False, True])
def test_sampler_maps_only_accelerated_winners(graph):
    x = torch.zeros(3, 32, dtype=torch.float16)
    v = torch.tensor([[1,2], [3,1], [1,2]], dtype=x.dtype)
    i = torch.tensor([[0,2], [3,1], [0,1]], dtype=torch.int32)
    h = NS(k=32, n=4, fp16=x, candidates=Mock(return_value=(v,i)))
    targets = torch.tensor([9,3,17,1]); counter=Counter(); d=Drafter()
    bind_draft_sampler(d,h,2,'individual','warp4',0,None,counter,
                       graph_counter=DraftGraphCounter('cpu') if graph else None,
                       targets=targets,target_vocab=20)
    args=(x,None,torch.tensor([0,1,-1]),None,None,None)
    assert d.sample_draft(*args,None).tolist()==[17,1,0]
    assert counter['draft_head_fast_rows']==3
    if not graph:
        # Native fallback already returns target IDs; must not remap twice.
        assert d.sample_draft(*args,object()).tolist()==[18]*3


def test_eagle_cli():
    a=parser().parse_args(['--model','qwen','--out','x','--methods','stock','swifthead-both',
                          '--speculative-config','{"method":"eagle3","model":"eagle","num_speculative_tokens":3,"use_local_argmax_reduction":false}'])
    assert a.speculative_config['method']=='eagle3'
    assert not a.speculative_config['use_local_argmax_reduction']
