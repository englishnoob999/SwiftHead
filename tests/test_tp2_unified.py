"""CPU contract checks for TP2 score/ID exchange and rank-local diagnostics."""
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
import torch
from swifthead.benchmarks.live_candidates import gather_greedy_candidates, verifier_logits
from swifthead.benchmarks.compact_verify import compact_argmax
from swifthead.benchmarks.live_draft import bind_draft_sampler, DraftGraphCounter
from swifthead.benchmarks.eval_worker import collect_routes


def test_tp2_winners_match_full_union():
    # Different local candidate widths (e.g. native vs approximate) need not
    # change the collective size. Tie breaks use the global vocabulary ID.
    v0=torch.tensor([[3,3,1],[2,0,-3],[-float('inf')]*3],dtype=torch.float16)
    i0=torch.tensor([[3,1,0],[2,3,1],[1,2,3]],dtype=torch.int32)
    v1=torch.tensor([[3],[4],[-float('inf')]],dtype=torch.float16)
    i1=torch.tensor([[2],[0],[1]],dtype=torch.int32)
    a,b=gather_greedy_candidates(v0,i0,0,None)
    c,d=gather_greedy_candidates(v1,i1,4,None)
    full=torch.cat((a.float(),b.float(),c.float(),d.float()),1)
    g=NS(world_size=2,all_gather=Mock(return_value=full))
    v,i=gather_greedy_candidates(v1,i1,4,g)
    assert g.all_gather.call_count==1
    assert g.all_gather.call_args.args[0].shape==(3,2)
    torch.testing.assert_close(compact_argmax(v,i),verifier_logits(torch.cat((v0,v1),1),torch.cat((i0,i1+4),1),8).argmax(1))


def test_rank_local_routes_and_shared_coverage():
    a=dict(info=dict(tp_rank=0,ready=True),counts=dict(fast_rows=20,target_packed_rows=20))
    b=dict(info=dict(tp_rank=1,ready=True),counts=dict(fast_rows=20,target_compact_rows=20))
    llm=NS(collective_rpc=Mock(return_value=[b,a]))
    assert collect_routes(llm,2)['workers']==[a,b]
    b['counts']['fast_rows']=19
    with pytest.raises(RuntimeError,match='disagree'):collect_routes(llm,2)


def test_eagle_tp2_graph_dispatch_and_mapping():
    class Drafter:
        def sample_draft(self,hidden_states,sample_src_positions,idx_mapping,temperature,seeds,draft_step,draft_logits,spec_step_idx=0,num_steps=1):
            raise AssertionError('unexpected stock path')
    x=torch.zeros((3,32),dtype=torch.float16)
    # Local second shard wins row 1, first shard wins tie row 0. Row 2 padded.
    v=torch.tensor([[3,2],[4,1],[0,0]],dtype=x.dtype)
    i=torch.tensor([[1,0],[0,1],[0,1]],dtype=torch.int32)
    remote=torch.tensor([[3,1],[2,0],[0,0]],dtype=torch.float32)
    local=torch.tensor([[3,3],[4,2],[0,2]],dtype=torch.float32)
    group=NS(world_size=2,all_gather=Mock(return_value=torch.cat((remote,local),1)))
    h=NS(k=32,n=2,fp16=x,candidates=Mock(return_value=(v,i)))
    d=Drafter(); counts=Counter(); counter=DraftGraphCounter('cpu')
    bind_draft_sampler(d,h,2,'individual','warp4',2,group,counts,graph_counter=counter,
                       targets=torch.tensor([9,7,3,5]),target_vocab=10,draft_vocab=4)
    assert d.sample_draft(x,None,torch.tensor([0,1,-1]),None,None,None,None).tolist()==[7,3,0]
    assert counts['draft_head_fast_rows']==3
    assert group.all_gather.call_count==1
