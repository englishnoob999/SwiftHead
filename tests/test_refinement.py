import pytest
import torch
from swifthead.refinement import (EXPERIMENTAL_REFINERS,SORTED_WARP,UNION,prepare_jobs,run_prepared,uses_sort)
from swifthead.selection import compact_rescore
from swifthead.benchmarks.profile_refinement import run_stats,graph_check,value_metrics,parser
from swifthead.benchmarks.evaluate import parser as eval_parser


def data(device):
    g=torch.Generator(device=device).manual_seed(42)
    w=torch.randn(65,128,device=device,dtype=torch.float16,generator=g)
    x=torch.randn(7,128,device=device,dtype=torch.float16,generator=g)
    # Unsorted, duplicates across rows, non-power-of-two tail of 7*11=77.
    ids=torch.randint(0,17,(7,11),device=device,generator=g,dtype=torch.int64)
    return x,w,ids


@pytest.mark.parametrize('method',EXPERIMENTAL_REFINERS)
def test_pair_order_and_duplicate_semantics(method):
    x,w,ids=data('cpu');ref=(x[:,None].float()*w[ids].float()).sum(-1).half()
    prepared=prepare_jobs(ids,method)
    if method in UNION:
        tok,order,ranks,unique,counts=prepared
        assert torch.equal(unique.gather(1,ranks.long()),tok)
        assert torch.equal(counts,(ranks[:,-1]+1))
    else:
        tok,order=prepared
        if uses_sort(method):
            assert torch.equal(tok.long(),ids.flatten()[order])
            assert torch.all(tok[1:]>=tok[:-1])
        else:assert order is None
    assert torch.equal(compact_rescore(x,w,ids,method),ref)
    assert torch.equal(run_prepared(x,w,ids,method,prepared),ref)


def test_logical_run_reuse():
    ids=torch.tensor([[5,2,1,0],[2,5,5,5]])
    s=run_stats(ids)
    assert s['jobs']==8 and s['unique_ids']==4 and s['candidate_reuse']==2
    assert s['logical_loads_p4']==4 and s['logical_reuse_p4']==2
    assert run_stats(torch.ones(3,5,dtype=torch.int32))['logical_loads_p4']==4


def test_cli_defaults():
    a=eval_parser().parse_args(['--model','x','--out','y']);assert a.draft_bits==2 and a.refiner=='warp4'
    for method in EXPERIMENTAL_REFINERS:
        assert eval_parser().parse_args(['--model','x','--out','y','--refiner',method]).refiner==method
    a=parser().parse_args(['--model','x','--out','y']);assert a.bits==2 and a.coarse=='humming'


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('method',EXPERIMENTAL_REFINERS)
def test_cuda_candidates_and_changed_graph(method):
    x,w,ids=data('cuda');ref=compact_rescore(x,w,ids,'warp4');y=compact_rescore(x,w,ids,method)
    if method in SORTED_WARP:assert torch.equal(y.view(torch.int16),ref.view(torch.int16))
    else:torch.testing.assert_close(y,ref,atol=.04,rtol=.005)
    assert graph_check(lambda z,j:compact_rescore(z,w,j,method),x,ids,x.device)
